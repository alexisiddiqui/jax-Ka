"""Refresh SAbDab AF contexts for repair-v2; retain unchanged source receipts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,wait,FIRST_COMPLETED
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter,encode,finalize_workers
from pkatrain.afdb_augmentation import MappingPolicy
from pkatrain.afdb_native import atom_sha256,load_native
from pkatrain.afdb_repaired import repaired_frame,frames,graph_inputs,fingerprint
from afdb_v7_census import reference_map
from types import SimpleNamespace
import afdb_v7_pilot as geometry
import afdb_v7_release as feature
import afdb_v7_pkai_pilot as teacher
import afdb_v7_pkai_release as annotation

SOURCES=['pinder','pkpdb','sabdab'];REUSE=['pinder','pkpdb'];CONFIG=None


def read(path):return json.loads(Path(path).read_text())


def write_rows(path,rows):
    if not rows:pq.write_table(pa.table({'unit_id':pa.array([],pa.string())}),path,compression='zstd')
    else:pq.write_table(teacher.outcomes_table(rows),path,compression='zstd')


def query_identity(graph):
    h=hashlib.sha256()
    for k in ['query_residue','query_group','query_site','site_residue','site_type']:
        h.update(k.encode());h.update(np.asarray(graph[k]).tobytes())
    return h.hexdigest()


def assert_same_owners(old,new,source):
    a={r['unit_id']:r for r in old if r['source']==source};b={r['unit_id']:r for r in new if r['source']==source}
    if a!=b:raise ValueError('Unchanged-source ownership, role or sampling changed: '+source)


def merge_candidates(chain,previous,pdbe,model_status):
    """Retain the authoritative old per-chain map and extend by source authors."""
    own=set(chain['author_chains']);known={c['accession'] for c in chain['candidates']}
    prior=set()
    if previous is not None:
        if (previous['chain']!=chain['chain'] or previous['side']!=chain['side']
            or set(previous['author_chains'])!=own):raise ValueError('Previous accession candidates belong to another biological chain')
        prior={c['accession'] for c in previous['candidates']};known.update(prior)
    known.update(a for c in own for a in pdbe.get('authors',{}).get(c,[]))
    chain['candidates']=[dict(accession=a,availability=model_status.get(a,'unqueried'),legacy=None) for a in sorted(known)]
    chain['accession_mapping_status']+=';authoritative_previous_census;pdbe_author_mapping'
    chain['pdbe_lookup_status']=pdbe.get('status','not_cached')
    if not prior<={c['accession'] for c in chain['candidates']}:raise ValueError('Lost a previous accession candidate')


def pdbe_metadata(root,cache_path,pdbs):
    from afdb_v7_pdbe import lookup
    with AugmentationStore(cache_path) as cached:
        result={p:cached.raw(p)['metadata'] for p in pdbs if p in cached.by_id}
    missing=sorted(set(pdbs)-result.keys());pins={str(cache_path/'manifest.json'):digest(cache_path/'manifest.json')}
    todo=missing
    for attempt in range(3):
        if not todo:break
        path=root/f'pdbe-delta-{attempt}'
        if not (path/'manifest.json').exists():
            with ReleaseWriter(path,dict(parent_cache_sha256=digest(cache_path/'manifest.json'),pdbs=todo),zstd_level=1) as writer:
                with ThreadPoolExecutor(4) as pool:
                    for start in range(0,len(todo),8):
                        for meta,arrays in pool.map(lookup,todo[start:start+8]):
                            if meta['pdb'] not in writer.ids:writer.add(meta['pdb'],meta,arrays,summary=dict(status=meta['status']))
                        writer.checkpoint()
                        atomic_json(root/'mapping-progress.json',dict(attempt=attempt,done=len(writer.ids),expected=len(todo)))
                writer.finish(expected_ids=todo)
        with AugmentationStore(path) as store:
            for p in todo:result[p]=store.raw(p)['metadata']
        pins[str(path/'manifest.json')]=digest(path/'manifest.json')
        todo=[p for p in missing if result[p]['status']=='lookup_error']
    if todo:raise ValueError('Unresolved new PDBe metadata lookups: '+repr(todo))
    return result,pins,len(missing)


def init_inventory(config,cpus):
    global CONFIG
    import multiprocessing
    ident=multiprocessing.current_process()._identity
    os.sched_setaffinity(0,{cpus[((ident[-1] if ident else 1)-1)%len(cpus)]});CONFIG=config


def inventory_one(member):
    from biotite.structure.io import pdbx
    import biotite.structure as struc
    from jaxpropka.parameters import ALPHABET,THREE_TO_INDEX
    uid=member['unit_id'];row=copy.deepcopy(member);cfg=CONFIG
    store=frames(cfg['repair_store']);entry=store.by_id[uid]
    gs,records,packed=graph_inputs(cfg['graph_manifest'],cfg['graph_manifest_sha256']);record=records[member['id']]
    proof=dict(store=cfg['repair_store'],frame_sha256=entry['sha256'],tier=entry['summary']['repair_tier'],
        graph_manifest=cfg['graph_manifest'],graph_manifest_sha256=cfg['graph_manifest_sha256'],graph_record_sha256=fingerprint(record),
        native_prepared_store=cfg['native_prepared_store'],native_prepared_frame_sha256=None)
    if proof['tier']=='native':proof['native_prepared_frame_sha256']=frames(cfg['native_prepared_store']).by_id[uid]['sha256']
    row.update(native_adapter='sabdab-repair-v2',native_repair=proof,native_context_sha256=record['native_coordinate_sha256'])
    frame=repaired_frame(row);meta=frame['metadata']['structure']
    atoms=pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(frame['arrays']['canonical_cif'].tobytes().decode())),
        model=1,altloc='occupancy',use_author_fields=True,include_bonds=True)
    if atom_sha256(atoms)!=row['native_context_sha256']:raise ValueError('Repaired coordinate mismatch: '+uid)
    native=frames(cfg['original_prepared']).raw(uid)
    source_map=cfg['old_sabdab_maps'].get(uid)
    if source_map is None:
        _,authors,labels,status=reference_map((uid,'',native['arrays']['source_cif'].tobytes()))
    else:authors,labels,status=source_map
    pdb_id=member['id'][8:12]
    if not authors and pdb_id in cfg['old_pdb_maps']:authors,labels,status=cfg['old_pdb_maps'][pdb_id]
    descriptions={c['chain']:c for c in meta['chains']};chains=[]
    for chain in dict.fromkeys(map(str,atoms.chain_id)):
        part=atoms[atoms.chain_id==chain];starts=struc.get_residue_starts(part)
        sequence=''.join(ALPHABET[THREE_TO_INDEX[str(part.res_name[i])]] for i in starts)
        own=descriptions[chain];side=meta['side_by_chain'][chain]
        if side not in ['A','B']:raise ValueError('Missing biological side')
        authors_own=own.get('source_author_chains') or [own['source_author_chain']]
        accessions=sorted({acc for c in authors_own for acc in authors.get(c,[])})
        chains.append(dict(chain=chain,ordinal=len(chains),side=side,chain_class='antibody' if side=='A' else 'antigen',
            sequence=sequence,sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),residues=len(sequence),
            author_chains=authors_own,accession_mapping_status=status,
            candidates=[dict(accession=a,availability=cfg['model_status'].get(a,'unqueried'),legacy=None) for a in accessions]))
    row.update(chains=chains,n_res=sum(c['residues'] for c in chains),expected_dims={k:int(record[k]) for k in ['n','q','s']},
        input_scope_id=record['input_scope_id'],input_pins=cfg['row_pins'],pilot_cell='repair_v2_full_population',population_weight=1.,
        native_control=False,new_to_pool=uid not in cfg['old_ids'],
        _default_query_mask=(~(np.asarray(record['query_functional_atoms_rebuilt'],bool)|np.asarray(record['query_modelled_residue'],bool))).tolist())
    if row['n_res']!=member['n_res'] or row['n_res']!=record['n']:raise ValueError('Repaired native residue count differs')
    # The real adapter verifies source roles, full graph bytes, site-key order
    # and default rebuilt-site exclusions for EVERY owner before construction.
    loaded=load_native(row,runtime=cfg['runtime'],audit=cfg['audit'],native_root=cfg['native_root'])
    row['_query_identity_sha256']=query_identity(loaded['graph'])
    row['_native_label_digest']=geometry.native_label_digest(loaded['graph'])
    return row


def prepare(args):
    require_compute(threads=args.workers+1);started=time.monotonic();root=args.root;root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists():raise FileExistsError('Immutable refresh already prepared')
    old=read(args.previous/'run.json');pools=args.repair/'pool-v7-repair-v2'
    members=pq.read_table(pools/'membership.parquet').to_pylist()
    original=pq.read_table(Path(old['native_root'])/'pools-v2/membership.parquet').to_pylist()
    new=[r for r in members if r['source']=='sabdab'];old_ids={r['unit_id'] for r in original if r['source']=='sabdab'}
    if len(new)!=5531 or len(old_ids)!=4719 or not old_ids<={r['unit_id'] for r in new}:raise ValueError('Unexpected repaired owner set')
    reuse={};pins={};source_paths=read(pools/'candidate.json')['sources']
    for source in REUSE:
        assert_same_owners(original,members,source)
        paths=[(Path(old['native_root'])/'pools-v2'/name,pools/name) for name in [source+'.tsv',source+'-val.tsv']]
        a=Path(old['native_root'])/'candidate-manifests-v2'/(source+'.json');b=pools/(source+'-manifest.json');paths.append((a,b))
        for a,b in paths:
            if digest(a)!=digest(b):raise ValueError('Unchanged source bytes differ: '+str(b))
            pins[str(a)]=digest(a);pins[str(b)]=digest(b)
        reuse[source]=dict(native_membership_identical=True,native_manifest_identical=True,
            coordinate_store=str(args.previous/'views'/source),coordinate_manifest_sha256=digest(args.previous/'views'/source/'manifest.json'),
            annotation_store=str(args.previous_labels/'annotations'/source),annotation_manifest_sha256=digest(args.previous_labels/'annotations'/source/'manifest.json'),
            original_coordinate_membership_sha256=old['membership_sha256'],current_membership_sha256=digest(pools/'membership.parquet'),
            receipt_policy='retain-original-frame-receipts; source-native-ownership-and-contexts-identical')
        for kind in ['coordinate','annotation']:pins[reuse[source][kind+'_store']+'/manifest.json']=reuse[source][kind+'_manifest_sha256']
    # Reused teachers must retain the exact source owner, role and native/view context.
    owners=pq.read_table(args.previous_labels/'owners.parquet').to_pylist();by_id={r['unit_id']:r for r in members}
    for owner in owners:
        if owner['source'] not in REUSE:continue
        if owner['operational_role']!=by_id[owner['unit_id']]['operational_role']:raise ValueError('Reused teacher role changed')
    graph_manifest=args.repair/'graphs/training/gqt-production-v2/sabdab/manifest-v1.json'
    graph=read(graph_manifest);row_files=[args.repair/'build-packed/manifest.json',args.repair/'native-prepared/manifest.json',
        Path(graph['store'])/'verification.json']
    cfg=dict(runtime=old['runtime'],audit=old['audit'],native_root=old['native_root'],
        repair_store=str(args.repair/'build-packed'),native_prepared_store=str(args.repair/'native-prepared'),
        original_prepared=str(Path(old['audit'])/'sabdab/prepared'),graph_manifest=str(graph_manifest),graph_manifest_sha256=digest(graph_manifest),
        old_ids=old_ids,old_sabdab_maps=read(args.mapping_census/'sabdab-accession-mappings.json'),
        old_pdb_maps=read(args.mapping_census/'accession-mappings.json')['results'],
        row_pins=[dict(path=str(p),sha256=digest(p)) for p in row_files],model_status={})
    model_paths=[]
    for kind in ['cached','new']:
        cat=read(args.previous/'models'/f'{kind}-catalogue.json');model_paths+=cat['paths']
        for path in cat['paths']:
            pins[path+'/manifest.json']=digest(Path(path)/'manifest.json')
            with AugmentationStore(path) as s:
                cfg['model_status'].update({r['id']:r['summary']['status'] for r in s.rows})
    cpus=sorted(os.sched_getaffinity(0))[1:];rows=[]
    if args.native_census_reuse is not None:
        rows=pq.read_table(args.native_census_reuse).to_pylist();mapped={r['unit_id']:r for r in new}
        if len(rows)!=len(new) or {r['unit_id'] for r in rows}!=set(mapped):raise ValueError('Native census reuse differs from repaired membership')
        with AugmentationStore(cfg['repair_store']) as selected:
            native_records={r['id']:r for r in graph['records']}
            for row in rows:
                member=mapped[row['unit_id']];record=native_records[row['id']]
                if (row['operational_role']!=member['operational_role'] or row['n_res']!=member['n_res']
                    or selected.by_id[row['unit_id']]['sha256']!=row['native_repair']['frame_sha256']
                    or fingerprint(record)!=row['native_repair']['graph_record_sha256']):raise ValueError('Native census context changed')
                for p in row['input_pins']:
                    if digest(p['path'])!=p['sha256']:raise ValueError('Native census input changed')
        pins[str(args.native_census_reuse)]=digest(args.native_census_reuse)
    else:
      with ProcessPoolExecutor(args.workers,initializer=init_inventory,initargs=(cfg,cpus)) as pool:
        pending={};iterator=iter(new)
        for _ in range(args.workers*2):
            r=next(iterator,None)
            if r is not None:pending[pool.submit(inventory_one,r)]=r['unit_id']
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future);rows.append(future.result())
                r=next(iterator,None)
                if r is not None:pending[pool.submit(inventory_one,r)]=r['unit_id']
            if len(rows)%32<len(done):atomic_json(root/'prepare-progress.json',dict(checked=len(rows),expected=len(new)))
    prior_rows=pq.read_table(Path(old['census'])/'units.parquet',columns=['unit_id','chains'],filters=[('source','=','sabdab')]).to_pylist()
    prior={r['unit_id']:{c['chain']:c for c in r['chains']} for r in prior_rows}
    pdbe,pdbe_pins,new_pdbe=pdbe_metadata(root,args.pdbe_cache,sorted({r['id'][8:12] for r in rows}));pins.update(pdbe_pins)
    for row in rows:
        for chain in row['chains']:merge_candidates(chain,prior.get(row['unit_id'],{}).get(chain['chain']),pdbe[row['id'][8:12]],cfg['model_status'])
    rows.sort(key=lambda r:r['unit_id']);write_rows(root/'census.parquet',rows)
    needed=sorted({c['accession'] for row in rows for chain in row['chains'] for c in chain['candidates']})
    missing=sorted(set(needed)-cfg['model_status'].keys())
    shards=[];(root/'inventory').mkdir(exist_ok=True)
    for batch,weight in annotation.balanced_shards(rows,max_records=700):
        i=len(shards);p=root/'inventory'/f'{i:04d}.parquet';write_rows(p,batch)
        shards.append(dict(index=i,source='sabdab',phase='new',path=str(p),sha256=digest(p),units=len(batch),weight=weight))
    for p in row_files+[graph_manifest,pools/'membership.parquet',pools/'candidate.json',args.code_manifest,
        args.mapping_census/'sabdab-accession-mappings.json',args.mapping_census/'accession-mappings.json',
        Path(old['census'])/'units.parquet',Path(old['census'])/'manifest.json',args.previous/'run.json',
        Path(cfg['original_prepared'])/'manifest.json',Path(old['legacy_manifest']),
        args.previous/'completion.json',args.previous_labels/'completion.json',root/'census.parquet']:
        pins[str(p)]=digest(p)
    for p,sha in read(args.code_manifest)['files'].items():pins[str(args.code_manifest.parent/p)]=sha
    run=dict(kind='afdb-v7-repaired-sabdab-refresh-v1',full_release_authorized=True,full_annotation_authorized=True,
        training_activated=False,training_qualified=False,release_active=False,canary=False,all_compute_on_coulson=True,
        runtime=old['runtime'],audit=old['audit'],native_root=old['native_root'],units=len(rows),datasets={'sabdab':len(rows)},
        repaired_pool=str(pools),repaired_source_manifest=str(graph_manifest),repair_root=str(args.repair),previous=str(args.previous),
        previous_labels=str(args.previous_labels),membership_sha256=digest(pools/'membership.parquet'),policy_sha256=MappingPolicy().sha256,
        source_reuse=reuse,input_pins=pins,shards=shards,needed_accessions=needed,missing_accessions=missing,
        prior_model_paths=model_paths,legacy_manifest=old['legacy_manifest'],archives=old['archives'],
        teacher_config=read(args.previous_labels/'run.json')['config'],
        qualification_pending=['alternate gap/component environment masks','training-loader label wiring'])
    atomic_json(root/'reuse-audit.json',reuse);atomic_json(root/'run.json',run)
    atomic_json(root/'status.json',dict(status='repaired_inventory_verified',units=len(rows),new_owners=len(rows)-len(old_ids),
        repair_tiers=dict(Counter(r['native_repair']['tier'] for r in rows)),new_accessions=len(missing),needed_accessions=len(needed),
        shards=len(shards),new_pdbe_lookups=new_pdbe,previous_candidate_preservation='passed',
        wall_s=time.monotonic()-started,training_activated=False))
    print(json.dumps(read(root/'status.json'),indent=2),flush=True)


def fetch(args):
    require_compute(threads=5);run=feature.checked_run(args.root)
    from pkatrain.afdb_models import build_cache
    root=args.root/'models';root.mkdir(exist_ok=True)
    delta=root/'delta'
    if not (delta/'manifest.json').exists():
        build_cache(run['missing_accessions'],delta,legacy_manifest=run['legacy_manifest'],archives=run['archives'],workers=4)
    stores=[AugmentationStore(delta)]
    for attempt in range(2):
        statuses={}
        for s in stores:statuses.update({r['id']:r['summary']['status'] for r in s.rows})
        todo=[a for a,s in statuses.items() if s=='fetch_error']
        if not todo:break
        path=root/f'delta-retry-{attempt}'
        if not (path/'manifest.json').exists():build_cache(todo,path,legacy_manifest=run['legacy_manifest'],archives=run['archives'],workers=4)
        stores.append(AugmentationStore(path))
    merged=root/'delta-resolved'
    if not (merged/'manifest.json').exists():
        with ReleaseWriter(merged,dict(retry_manifests={str(s.path):digest(s.path/'manifest.json') for s in stores}),zstd_level=1) as w:
            for acc in run['missing_accessions']:
                if acc in w.ids:continue
                source=next(s for s in reversed(stores) if acc in s.by_id);f=source.raw(acc)
                w.add(acc,f['metadata'],f['arrays'],summary=dict(source.by_id[acc]['summary']))
            w.finish(expected_ids=run['missing_accessions'])
    with AugmentationStore(merged) as s:counts=dict(Counter(r['summary']['status'] for r in s.rows))
    if counts.get('fetch_error'):raise ValueError('Unresolved AFDB lookup errors; feature publication held')
    previous=Path(run['previous'])/'models'
    # Original source receipts and model bytes remain immutable dependencies.
    cached=read(previous/'cached-catalogue.json');new=read(previous/'new-catalogue.json')
    atomic_json(root/'cached-catalogue.json',cached)
    paths=[str(merged)]+new['paths']
    atomic_json(root/'new-catalogue.json',dict(paths=paths,manifests={p:digest(Path(p)/'manifest.json') for p in paths},counts=counts))
    atomic_json(root/'completion.json',dict(status='model_dependencies_closed',new_accessions=len(run['missing_accessions']),counts=counts))
    views=args.root/'views';views.mkdir(exist_ok=True)
    for source in REUSE:
        target=Path(run['previous'])/'views'/source;link=views/source
        if link.exists():
            if link.resolve()!=target.resolve():raise ValueError('Reused AF source link differs')
        else:link.symlink_to(target,target_is_directory=True)
    print(json.dumps(read(root/'completion.json'),indent=2),flush=True)


def model_paths(root):
    result=[]
    for phase in ['new','cached']:
        cat=read(root/'models'/f'{phase}-catalogue.json')
        for p,sha in cat['manifests'].items():
            if digest(Path(p)/'manifest.json')!=sha:raise ValueError('Model dependency changed')
        result+=cat['paths']
    return result


def init_canary(paths,options,config,cpus):
    import multiprocessing
    index=(multiprocessing.current_process()._identity[-1]-1)%len(cpus);os.sched_setaffinity(0,{cpus[index]})
    feature.initialise(paths,options);teacher.CONFIG=config


def canary_one(row):
    from pkabench.afdb_labels import reconstruct,atom_array,remove_internal_donor_oxt
    result,original,alternate,metadata=geometry.build_one(row)
    if alternate is None:return result
    native=load_native(row,runtime=geometry.OPTIONS['runtime'],audit=geometry.OPTIONS['audit'],native_root=geometry.OPTIONS['native_root'])
    replay=reconstruct(row,native,dict(metadata=metadata,arrays=alternate),geometry.MODEL_CACHE.raw)
    if query_identity(alternate)!=row['_query_identity_sha256']:raise ValueError('Canary changed native query identity')
    if not np.array_equal(alternate['native_default_query_mask'],row['_default_query_mask']):raise ValueError('Canary changed rebuilt-site exclusions')
    atoms=atom_array(replay,native['names'],native['keys']);atoms,removed=remove_internal_donor_oxt(atoms,native['keys'],alternate['residue_source'])
    try:
        with tempfile.TemporaryDirectory(prefix='af-refresh-canary-',dir=teacher.CONFIG['scratch']) as d:
            prediction,arrays=teacher.predict(atoms,row,teacher.real_termini(row,native),Path(d),'alternate')
        result['teacher_status']='obtained';result['teacher_sites']=sum(map(len,prediction['labels']['pkai'].values()))
    except Exception as exc:result.update(teacher_status='withheld',teacher_error=repr(exc))
    return result


def canary(args):
    require_compute(threads=args.workers+1);run=feature.checked_run(args.root);rows=pq.read_table(args.root/'census.parquet').to_pylist()
    sample={}
    for tier in ['native','full','sidechain_only']:
        for role in ['train','validation']:
            group=sorted([r for r in rows if r['native_repair']['tier']==tier and r['operational_role']==role],key=lambda r:(r['n_res'],r['unit_id']))
            for index in np.linspace(0,max(0,len(group)-1),min(8,len(group)),dtype=int):sample[group[int(index)]['unit_id']]=group[int(index)]
    group=sorted([r for r in rows if r['new_to_pool']],key=lambda r:(r['n_res'],r['unit_id']))
    for index in np.linspace(0,len(group)-1,12,dtype=int):sample[group[int(index)]['unit_id']]=group[int(index)]
    old_outcomes=pq.read_table(Path(run['previous'])/'views/sabdab/outcomes.parquet',columns=['unit_id','status']).to_pylist()
    was_built={r['unit_id'] for r in old_outcomes if r['status']=='built'}
    group=sorted([r for r in rows if r['unit_id'] in was_built],key=lambda r:(r['n_res'],r['unit_id']))
    for index in np.linspace(.05*(len(group)-1),.95*(len(group)-1),20,dtype=int):sample[group[int(index)]['unit_id']]=group[int(index)]
    config=dict(run['teacher_config']);config['release']=str(args.root)
    with tempfile.TemporaryDirectory(prefix='af-refresh-canary-') as scratch:
        config['scratch']=scratch;options={k:run[k] for k in ['runtime','audit','native_root','membership_sha256']}
        with ProcessPoolExecutor(args.workers,initializer=init_canary,initargs=(model_paths(args.root),options,config,sorted(os.sched_getaffinity(0))[1:])) as pool:
            results=list(pool.map(canary_one,sample.values(),chunksize=1))
    write_rows(args.root/'canary-outcomes.parquet',results)
    counts=Counter(r['status'] for r in results);success=sum(r.get('teacher_status')=='obtained' for r in results)
    receipt=dict(status='passed' if not counts.get('native_or_build_error') and success else 'failed',
        units=len(results),feature_counts=dict(counts),teacher_success=success,
        tiers=dict(Counter(r['native_repair']['tier'] for r in sample.values())),new_owners=sum(r['new_to_pool'] for r in sample.values()))
    atomic_json(args.root/'canary.json',receipt);print(json.dumps(receipt,indent=2),flush=True)
    if receipt['status']!='passed':raise ValueError('Repaired AF canary failed')


def verify_features(args):
    require_compute(threads=2);run=feature.checked_run(args.root);expected={};outcomes=[];workers=[]
    for shard in run['shards']:
        path=args.root/'views/sabdab/workers'/f"{shard['index']:04d}";proof=read(path/'complete.json')
        if proof['processing_errors'] or proof['inventory_sha256']!=shard['sha256']:raise ValueError('Feature processing errors hold publication')
        if digest(path/'outcomes.parquet')!=proof['outcomes_sha256']:raise ValueError('Feature outcomes changed')
        outcomes+=pq.read_table(path/'outcomes.parquet').to_pylist();workers.append(path)
        for r in pq.read_table(shard['path']).to_pylist():expected[r['unit_id']]=r
    if len(outcomes)!=len(expected) or {r['unit_id'] for r in outcomes}!=set(expected):raise ValueError('Incomplete repaired feature outcomes')
    for out in outcomes:
        expected[out['unit_id']]['_outcome']=out
        if out['native_label_digest']!=expected[out['unit_id']]['_native_label_digest']:raise ValueError('Native labels or query identity changed during feature construction')
    check_base=feature.validate_frame(expected,run)
    def check(frame,item):
        check_base(frame,item);row=expected[item['id']];arrays=frame['arrays'];meta=frame['metadata']
        if query_identity(arrays)!=row['_query_identity_sha256']:raise ValueError('AF view changed repaired source query keys')
        if not np.array_equal(arrays['native_default_query_mask'],row['_default_query_mask']):raise ValueError('Repaired query mask changed')
        if meta['native_repair_tier']!=row['native_repair']['tier']:raise ValueError('Repair tier provenance changed')
    ids=sorted(r['unit_id'] for r in outcomes if r['status']=='built');path=args.root/'views/sabdab'
    if not (path/'manifest.json').exists():
        finalize_workers(path,workers,dict(kind=feature.KIND,source='sabdab',membership_sha256=run['membership_sha256'],
            run_sha256=digest(args.root/'run.json'),release_active=False),expected_ids=ids,check_record=check)
    with AugmentationStore(path) as store:
        if set(store.by_id)!=set(ids):raise ValueError('Repaired AF view inventory differs')
        indexed=store.by_id
        label_paths=[];(args.root/'label-inventory').mkdir(exist_ok=True)
        for shard in run['shards']:
            rows=[]
            for row in pq.read_table(shard['path']).to_pylist():
                uid=row['unit_id']
                if uid not in indexed:continue
                item=indexed[uid];row.update(_annotation_run_sha256=digest(args.root/'run.json'),
                    _view_frame_sha256=item['sha256'],_view_manifest_sha256=digest(path/'manifest.json'),_view_raw_bytes=item['raw_bytes'])
                rows.append(row)
            p=args.root/'label-inventory'/f"{shard['index']:04d}.parquet";write_rows(p,rows)
            label_paths.append(dict(index=shard['index'],path=str(p),sha256=digest(p),units=len(rows)))
    write_rows(path/'outcomes.parquet',outcomes)
    atomic_json(args.root/'label-plan.json',dict(run_sha256=digest(args.root/'run.json'),
        view_manifest_sha256=digest(path/'manifest.json'),units=len(ids),shards=label_paths))
    atomic_json(path/'summary.json',dict(status='repaired_source_views_verified',units=len(expected),views=len(ids),counts=dict(Counter(r['status'] for r in outcomes)),
        manifest_sha256=digest(path/'manifest.json'),training_activated=False))
    print(json.dumps(read(path/'summary.json'),indent=2),flush=True)


def labels(args):
    require_compute(threads=args.workers+1);run=feature.checked_run(args.root);plan=read(args.root/'label-plan.json')
    if plan['run_sha256']!=digest(args.root/'run.json'):raise ValueError('Label plan run changed')
    index=args.shard if args.shard is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    shard=next(s for s in plan['shards'] if s['index']==index);path=Path(shard['path'])
    if digest(path)!=shard['sha256']:raise ValueError('Label inventory changed')
    rows=pq.read_table(path).to_pylist();output=args.root/'annotations/sabdab/workers'/f'{index:04d}'
    provenance=dict(kind=annotation.KIND,annotation_run_sha256=plan['run_sha256'],inventory_sha256=shard['sha256'],training_qualified=False)
    if (output/'manifest.json').exists():
        with AugmentationStore(output) as store:
            if store.manifest['provenance']!=provenance or set(store.by_id)!={r['unit_id'] for r in rows}:raise ValueError('Existing label shard differs')
        return
    config=dict(run['teacher_config']);config['release']=str(args.root)
    with tempfile.TemporaryDirectory(prefix='af-refresh-labels-') as scratch:
        config['scratch']=scratch
        with ReleaseWriter(output,provenance,zstd_level=1) as writer:
            results=annotation.saved_results(output,writer.rows);todo=iter([r for r in sorted(rows,key=lambda r:-r['n_res']) if r['unit_id'] not in writer.ids])
            with ProcessPoolExecutor(args.workers,initializer=teacher.init,initargs=(config,sorted(os.sched_getaffinity(0))[1:])) as pool:
                pending=set()
                for _ in range(args.workers):
                    row=next(todo,None)
                    if row is not None:pending.add(pool.submit(annotation.one,row))
                last=0.
                while pending:
                    done,pending=wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:
                        result,blob,raw=future.result();results.append(result)
                        writer.add_encoded(result['unit_id'],blob,raw,summary=dict(source='sabdab',status=result['status']))
                        row=next(todo,None)
                        if row is not None:pending.add(pool.submit(annotation.one,row))
                    if time.monotonic()-last>=15 or not pending:
                        writer.checkpoint();last=time.monotonic()
                        atomic_json(output/'progress.json',dict(done=len(results),expected=len(rows),statuses=dict(Counter(r['status'] for r in results))))
            writer.finish(expected_ids=[r['unit_id'] for r in rows])
    write_rows(output/'outcomes.parquet',results)
    atomic_json(output/'complete.json',dict(units=len(rows),statuses=dict(Counter(r['status'] for r in results)),manifest_sha256=digest(output/'manifest.json')))
    print(json.dumps(read(output/'complete.json'),indent=2),flush=True)


def finalize(args):
    require_compute(threads=2);run=feature.checked_run(args.root);run_sha=digest(args.root/'run.json');plan=read(args.root/'label-plan.json')
    owners={};workers=[]
    for shard in plan['shards']:
        path=Path(shard['path'])
        if digest(path)!=shard['sha256']:raise ValueError('Label inventory changed')
        workers.append(args.root/'annotations/sabdab/workers'/f"{shard['index']:04d}")
        for row in pq.read_table(path).to_pylist():
            owners[row['unit_id']]=dict(unit_id=row['unit_id'],source='sabdab',n_res=row['n_res'],operational_role=row['operational_role'],
                native_context_sha256=row['native_context_sha256'],view_frame_sha256=row['_view_frame_sha256'],view_manifest_sha256=row['_view_manifest_sha256'],
                assemblies=[dict(state=s,chains=cc,residues=sum(c['residues'] for c in row['chains'] if c['chain'] in cc)) for s,cc in __import__('pkabench.afdb_labels',fromlist=['assembly_chains']).assembly_chains(row).items()],
                default_query_mask=row['_default_query_mask'])
    results=[]
    def check(frame,item):
        owner=owners[item['id']];annotation.verify_annotation(frame,item,owner,run_sha,run['teacher_config']['teacher_input_pins'])
        if frame['metadata']['result']['status']==annotation.SUCCESS:
            if not np.array_equal(frame['arrays']['native_default_query_mask'],owner['default_query_mask']):raise ValueError('Teacher default rebuilt-query exclusions changed')
        results.append(frame['metadata']['result'])
    path=args.root/'annotations/sabdab'
    if not (path/'manifest.json').exists():
        finalize_workers(path,workers,dict(kind=annotation.KIND,annotation_run_sha256=run_sha,training_qualified=False),expected_ids=sorted(owners),check_record=check)
    else:
        with AugmentationStore(path) as store:
            store.verify_files()
            for uid,item in store.by_id.items():check(store.raw(uid),item)
    write_rows(args.root/'annotation-outcomes.parquet',results)
    write_rows(args.root/'withheld-annotations.parquet',[r for r in results if r['status']!=annotation.SUCCESS])
    publish_routes(args.root,run)
    receipt=dict(status='repaired_af_refresh_verified_inactive',native_sabdab_units=run['units'],
        sabdab_views=plan['units'],sabdab_annotation_counts=dict(Counter(r['status'] for r in results)),
        native_membership_sha256=run['membership_sha256'],reused_sources=run['source_reuse'],
        sabdab_view_manifest_sha256=digest(args.root/'views/sabdab/manifest.json'),
        sabdab_annotation_manifest_sha256=digest(path/'manifest.json'),training_activated=False,training_qualified=False,
        qualification_pending=run['qualification_pending'])
    atomic_json(args.root/'completion.json',receipt);atomic_json(args.root/'status.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)


def publish_routes(root,run):
    from pkatrain.loading import BucketPolicy
    pools=Path(run['repaired_pool']);candidate=read(pools/'candidate.json');routes=root/'routes';routes.mkdir(exist_ok=True)
    for source in REUSE:
        # Keep the original per-frame membership receipts. The audit proves
        # source owner/role/context equivalence to the newly assembled pool.
        original=read(Path(run['previous'])/'routes'/(source+'.json'))
        original['reuse_equivalence_receipt']=dict(path=str(root/'reuse-audit.json'),sha256=digest(root/'reuse-audit.json'),source=source)
        atomic_json(routes/(source+'.json'),original)
    overlay=read(run['repaired_source_manifest']);store=AugmentationStore(root/'views/sabdab');members=pq.read_table(pools/'membership.parquet').to_pylist()
    roles={r['unit_id']:r['operational_role'] for r in members};records={r['id']:r for r in overlay['records']};capacity=copy.deepcopy(records);receipts={}
    for uid,item in store.by_id.items():
        frame=store.raw(uid);md=frame['metadata'];cid=uid.split(':',1)[1];row=records[cid]
        if row['native_coordinate_sha256']!=md['native_context_sha256']:raise ValueError('Route native context differs')
        receipts[cid]=dict(recipient_unit_id=uid,recipient_context_sha256=md['native_context_sha256'],donor_kind='prediction',
            prediction_policy='recipient-native-scope-v1',frame_sha256=item['sha256'],donor_artifacts=md['donor_artifacts'],
            mapping_receipt_sha256=md['mapping_receipt_sha256'],membership_sha256=run['membership_sha256'])
        for k in ['k','sk']:capacity[cid][k]=max(row[k],item['summary'][k])
    overlay.update(augmentation_role_policy=dict(schema_version=2,membership_sha256=run['membership_sha256'],unit_roles=roles,
        records={str(root/'views/sabdab'):receipts},prediction_policy='recipient-native-scope-v1'),
        capacities=BucketPolicy.from_json(overlay['bucket_policy']).capacities(list(capacity.values())),
        alternate_release_manifest_sha256=digest(root/'views/sabdab/manifest.json'),release_active=False)
    atomic_json(routes/'sabdab.json',overlay)
    for source in candidate['sources']:
        path=routes/(source['dataset']+'.json');source.update(manifest=str(path),manifest_sha256=digest(path))
    candidate.update(version='pool-v7-repair-v2-af-refresh-v1',release_active=False,
        af_refresh_completion=str(root/'completion.json'),membership_sha256=run['membership_sha256'])
    atomic_json(root/'candidate.json',candidate);store.close()


def main():
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--root',type=Path,required=True);q.add_argument('--repair',type=Path,required=True)
    q.add_argument('--previous',type=Path,required=True);q.add_argument('--previous-labels',type=Path,required=True)
    q.add_argument('--code-manifest',type=Path,required=True);q.add_argument('--workers',type=int,default=32)
    q.add_argument('--mapping-census',type=Path,required=True)
    q.add_argument('--pdbe-cache',type=Path,required=True);q.add_argument('--native-census-reuse',type=Path)
    f=sub.add_parser('fetch');f.add_argument('--root',type=Path,required=True)
    c=sub.add_parser('canary');c.add_argument('--root',type=Path,required=True);c.add_argument('--workers',type=int,default=8)
    for name in ['verify-features','finalize']:
        s=sub.add_parser(name);s.add_argument('--root',type=Path,required=True)
    s=sub.add_parser('labels');s.add_argument('--root',type=Path,required=True);s.add_argument('--workers',type=int,default=16);s.add_argument('--shard',type=int)
    args=p.parse_args();{'prepare':prepare,'fetch':fetch,'canary':canary,'verify-features':verify_features,'labels':labels,'finalize':finalize}[args.command](args)


if __name__=='__main__':main()
