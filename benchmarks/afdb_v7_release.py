"""Authorised, resumable AF-view releases with cached-first Coulson stages."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain.afdb_augmentation import KIND, MappingPolicy
from pkatrain.afdb_models import build_cache
from pkatrain.augmentation_store import AugmentationStore, ReleaseWriter, encode, finalize_workers


def read(path): return json.loads(Path(path).read_text())


def checked_run(root):
    root=Path(root);run=read(root/'run.json')
    if not run.get('full_release_authorized'):raise ValueError('Full release lacks explicit authorisation receipt')
    for path,sha in run['input_pins'].items():
        if digest(path)!=sha:raise ValueError('Frozen full-release input changed: '+path)
    return run


def pin_queries(task):
    row,runtime=task;row=copy.deepcopy(row)
    if row['source']=='pinder':
        cifs=[Path(p['path']) for p in row['input_pins'] if Path(p['path']).name=='AB.cif.gz']
        if len(cifs)!=1:raise ValueError('Native PINDER CIF ambiguous')
        paths=[cifs[0].parent/name for name in ['sites.json','labels.json']]
    elif row['source']=='pkpdb':
        entry=Path(runtime)/'pretraining/pkpdb-full-v1/entries'/row['id']
        paths=[entry/name for name in ['sites.json','environment.json']]
    else:paths=[]
    old={p['path']:p['sha256'] for p in row['input_pins']}
    for path in paths:old[str(path)]=digest(path)
    row['input_pins']=[dict(path=p,sha256=s) for p,s in sorted(old.items())]
    row.setdefault('pilot_cell','full_population');row['population_weight']=1.
    return row


def prepare(args):
    require_compute(threads=args.workers+1)
    root=args.root;root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists():raise FileExistsError('Release already prepared')
    if not args.authorized:raise ValueError('Explicit full-release authorization is required')
    rows=pq.read_table(args.census/'units.parquet').to_pylist()
    if len({r['unit_id'] for r in rows})!=len(rows):raise ValueError('Duplicate native owners')
    if not args.canary and len(rows)!=90320:raise ValueError('Frozen full pool cardinality changed')
    with args.legacy_manifest.open() as stream:legacy={r['accession']:r for r in csv.DictReader(stream,delimiter='\t')}
    archives={p.name:str(p) for p in args.archive}
    reusable=set(a for a,r in legacy.items() if r['status']=='ok' and r.get('zip') in archives)
    prior_terminal=set()
    for path in args.prior_cache:
        with AugmentationStore(path) as store:
            for row in store.rows:
                if row['summary']['status'] in {'available','confirmed_absent'}:prior_terminal.add(row['id'])
    reusable|=prior_terminal
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(pin_queries,[(r,str(args.runtime)) for r in rows],chunksize=16))
    expected={}
    for source in ['pinder','sabdab','pkpdb']:
        manifest=read(args.native_root/'candidate-manifests-v2'/(source+'.json'))
        for record in manifest['records']:
            expected[source+':'+record['id']]={k:record[k] for k in ['n','q','s']}
    all_accessions={c['accession'] for r in rows for chain in r['chains'] for c in chain['candidates']}
    cached=sorted(all_accessions&reusable);new=sorted(all_accessions-reusable)
    (root/'inventory').mkdir();(root/'views').mkdir(exist_ok=True)
    shards=[]
    for source in ['pinder','sabdab','pkpdb']:
        for phase in ['cached','new']:
            selected=[]
            for row in rows:
                if row['source']!=source:continue
                accessions={c['accession'] for chain in row['chains'] for c in chain['candidates']}
                ready=accessions<=reusable
                if ready!=(phase=='cached'):continue
                row['expected_dims']=expected[row['unit_id']];selected.append(row)
            selected.sort(key=lambda r:(r['n_res'],r['unit_id']))
            for start in range(0,len(selected),args.shard_units):
                block=selected[start:start+args.shard_units];index=len(shards);path=root/'inventory'/f'{index:04d}.parquet'
                pq.write_table(pa.Table.from_pylist(block),path,compression='zstd')
                shards.append(dict(index=index,source=source,phase=phase,units=len(block),path=str(path),sha256=digest(path)))
    counts={s:sum(r['source']==s for r in rows) for s in ['pinder','sabdab','pkpdb']}
    inputs=[args.census/'manifest.json',args.census/'units.parquet',args.native_root/'pools-v2/membership.parquet',
        args.legacy_manifest,args.audit/'sabdab/prepared/manifest.json']
    inputs += [args.native_root/'candidate-manifests-v2'/(s+'.json') for s in counts]
    inputs += [p/'manifest.json' for p in args.prior_cache]
    inputs += args.archive
    run=dict(kind='afdb-v7-full-release-v1',full_release_authorized=True,training_activation_authorized=False,canary=args.canary,
        units=len(rows),datasets=counts,census=str(args.census),runtime=str(args.runtime),audit=str(args.audit),native_root=str(args.native_root),
        legacy_manifest=str(args.legacy_manifest),archives=archives,prior_caches=[str(p) for p in args.prior_cache],
        membership_sha256=digest(args.native_root/'pools-v2/membership.parquet'),policy_sha256=MappingPolicy().sha256,
        input_pins={str(p):digest(p) for p in inputs},shards=shards,model_accessions=dict(cached=cached,new=new),
        compression_level=1,all_compute_on_coulson=True,cpus_only=True,release_active=False)
    atomic_json(root/'run.json',run)
    atomic_json(root/'status.json',dict(status='prepared',units=len(rows),shards=len(shards),cached_accessions=len(cached),
        new_accessions=len(new),datasets=counts,full_release_authorized=True,release_active=False))
    print(json.dumps(read(root/'status.json'),indent=2),flush=True)


def fetch(args):
    require_compute(threads=args.workers+1)
    run=checked_run(args.root)
    accessions=run['model_accessions'][args.phase]
    prior=run['prior_caches']
    base=args.root/'models'/args.phase
    manifest=build_cache(accessions,base,legacy_manifest=run['legacy_manifest'],
        archives=run['archives'],workers=args.workers,prior_caches=prior)
    paths=[base]
    states={row['id']:row['summary']['status'] for row in read(base/'index.json')['records']}
    for attempt in range(1,3):
        errors=sorted(a for a,status in states.items() if status=='fetch_error')
        if not errors:break
        retry=args.root/'models'/f'{args.phase}-retry-{attempt}'
        build_cache(errors,retry,legacy_manifest=run['legacy_manifest'],archives=run['archives'],
            workers=args.workers,prior_caches=prior)
        states.update({row['id']:row['summary']['status'] for row in read(retry/'index.json')['records']});paths.insert(0,retry)
    counts=Counter(states.values())
    atomic_json(args.root/'models'/(args.phase+'-catalogue.json'),dict(paths=[str(p) for p in paths],
        manifests={str(p):digest(p/'manifest.json') for p in paths},counts=dict(counts)))
    atomic_json(base/'status.json',dict(status='models_published' if not counts['fetch_error'] else 'fetch_errors_held',phase=args.phase,
        counts=dict(counts),records=manifest['records'],release_active=False))
    print(json.dumps(dict(phase=args.phase,counts=dict(counts)),indent=2),flush=True)
    if counts['fetch_error']:raise RuntimeError('Transient or protocol fetch errors remain; dependent builds stay held')


def audit(args):
    """Reconcile every frozen unit, role, context and model dependency."""
    require_compute(threads=2);run=checked_run(args.root)
    members={r['unit_id']:r for r in pq.read_table(Path(run['native_root'])/'pools-v2/membership.parquet').to_pylist()}
    selected={};accessions=set();cached=set(run['model_accessions']['cached']);new=set(run['model_accessions']['new'])
    if cached&new:raise ValueError('Model phases overlap')
    for shard in run['shards']:
        if digest(shard['path'])!=shard['sha256']:raise ValueError('Shard inventory changed')
        rows=pq.read_table(shard['path']).to_pylist()
        if len(rows)!=shard['units']:raise ValueError('Shard count differs')
        for row in rows:
            uid=row['unit_id']
            if uid in selected:raise ValueError('Duplicated owner in full shards')
            member=members[uid]
            for key in ['source','id','operational_role','native_source_split','group','n_res']:
                if row[key]!=member[key]:raise ValueError('Frozen native membership differs: '+uid+':'+key)
            selected[uid]=row
            needed={c['accession'] for chain in row['chains'] for c in chain['candidates']}
            accessions|=needed
            if (needed<=cached)!=(shard['phase']=='cached'):raise ValueError('Model dependencies do not close for shard phase')
    if len(selected)!=run['units'] or (not run['canary'] and set(selected)!=set(members)):raise ValueError('Native population incomplete')
    if accessions!=cached|new:raise ValueError('Model catalogue does not cover full native candidates')
    for source in ['pinder','sabdab','pkpdb']:
        manifest=read(Path(run['native_root'])/'candidate-manifests-v2'/(source+'.json'))
        for record in manifest['records']:
            uid=source+':'+record['id']
            if uid not in selected:continue
            row=selected[uid]
            if record['operational_role']!=row['operational_role'] or record['native_coordinate_sha256']!=row['native_context_sha256']:
                raise ValueError('Current native route differs from frozen role/context: '+uid)
            if {key:record[key] for key in ['n','q','s']}!=row['expected_dims']:raise ValueError('Frozen query dimensions differ')
    receipt=dict(status='full_inventory_and_dependency_audit_passed',units=len(selected),models=len(accessions),
        cached_models=len(cached),new_models=len(new),datasets=run['datasets'],membership_sha256=run['membership_sha256'],
        inventory_files={s['path']:s['sha256'] for s in run['shards']})
    atomic_json(args.root/'inventory-validation.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='inventory_files'},indent=2),flush=True)


class Models:
    def __init__(self,paths):self.stores=[AugmentationStore(p) for p in paths]
    def raw(self,key):
        for store in self.stores:
            if key in store.by_id:return store.raw(key)
        raise KeyError('Unpublished or absent model inventory: '+key)


def initialise(paths,options):
    import afdb_v7_pilot as pilot
    pilot.MODEL_CACHE=Models(paths);pilot.OPTIONS=options


def one(row):
    from afdb_v7_pilot import build_one
    result,native,alternate,metadata=build_one(row)
    if native is not None:
        actual=dict(n=len(native['nodes']),q=len(native['query_residue']),s=len(native['site_residue']))
        if actual!=row['expected_dims']:
            result.update(status='native_or_build_error',error='Frozen native dimensions changed: '+str(actual));alternate=None
    compressed=None
    if alternate is not None:
        t=time.monotonic();compressed,raw_bytes=encode(dict(metadata,parent=row['unit_id']),alternate,zstd_level=1)
        result.update(compression_s=time.monotonic()-t,raw_bytes=raw_bytes,compressed_bytes=len(compressed),
            frame_sha256=hashlib.sha256(compressed).hexdigest(),dims=dict(n=len(alternate['nodes']),k=alternate['neighbors'].shape[1],
                q=len(alternate['query_residue']),s=len(alternate['site_residue']),sk=alternate['site_neighbors'].shape[1]))
        result['mapping_receipt_sha256']=metadata['mapping_receipt_sha256']
    # Detailed mapping pairs/transforms live once in the compressed frame.
    # Outcomes remain small enough to inspect and combine for every native unit.
    compact_chains=[{k:v for k,v in c.items() if k not in {'mapping_pairs','transform'}} for c in result.get('chains',[])]
    result['chains']=compact_chains
    return result,compressed


def outcome_row(result):
    return dict(unit_id=result['unit_id'],source=result['source'],status=result['status'],n_res=result['n_res'],
        wall_s=result['wall_s'],cpu_s=result['cpu_s'],compressed_bytes=result.get('compressed_bytes',0),
        frame_sha256=result.get('frame_sha256'),native_label_digest=result.get('native_label_digest'),
        mapping_receipt_sha256=result.get('mapping_receipt_sha256'),
        native_keys_sha256=result.get('native_keys_sha256'),composition=result.get('detail',{}).get('composition'),
        error=result.get('error'),detail_json=json.dumps(result.get('detail',{}),sort_keys=True),
        chains_json=json.dumps(result.get('chains',[]),sort_keys=True),donors_json=json.dumps(result.get('donor_artifacts',[]),sort_keys=True))


def build(args):
    require_compute(threads=args.workers+1);run=checked_run(args.root)
    index=args.shard if args.shard is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    shard=run['shards'][index]
    if digest(shard['path'])!=shard['sha256']:raise ValueError('Shard inventory changed')
    rows=pq.read_table(shard['path']).to_pylist();root=args.root/'views'/shard['source']/'workers'/f'{index:04d}'
    if (root/'complete.json').exists():
        receipt=read(root/'complete.json')
        if receipt['inventory_sha256']!=shard['sha256']:raise ValueError('Completed shard identity changed')
        if receipt['processing_errors']:raise RuntimeError('Shard processing errors remain held for repair')
        print('already complete',index,flush=True);return
    phases=['cached'] if shard['phase']=='cached' else ['new','cached']
    model_paths=[]
    for phase in phases:
        catalogue=args.root/'models'/(phase+'-catalogue.json')
        if catalogue.exists():
            cat=read(catalogue)
            if cat['counts'].get('fetch_error',0):raise ValueError('Unresolved model fetch errors')
            for path,sha in cat['manifests'].items():
                if digest(Path(path)/'manifest.json')!=sha:raise ValueError('Model catalogue changed')
            model_paths.extend(Path(p) for p in cat['paths'])
        else:model_paths.append(args.root/'models'/phase)
    model_pins={str(p):digest(p/'manifest.json') for p in model_paths}
    options={k:run[k] for k in ['runtime','audit','native_root','membership_sha256']}
    provenance=dict(kind=KIND,source=shard['source'],run_sha256=digest(args.root/'run.json'),
        inventory_sha256=shard['sha256'],models=model_pins,policy_sha256=run['policy_sha256'],
        membership_sha256=run['membership_sha256'],release_active=False,pilot_only=run['canary'])
    results=[];started=time.monotonic();completed=set()
    checkpoint=root/'outcomes-checkpoint.json'
    if checkpoint.exists():results=read(checkpoint);completed={r['unit_id'] for r in results}
    if (root/'manifest.json').exists():
        with AugmentationStore(root) as store:
            if len(results)!=len(rows) or store.manifest['provenance']!=provenance:raise ValueError('Published worker recovery differs')
            if {r['unit_id'] for r in results}!={r['unit_id'] for r in rows} or set(store.by_id)!={r['unit_id'] for r in results if r['status']=='built'}:
                raise ValueError('Published worker recovery inventory differs')
            store.verify_files();manifest=store.manifest
        finish_shard(root,shard,rows,results,manifest,started)
        return
    with ReleaseWriter(root,provenance,zstd_level=1) as writer:
        # Outcomes are checkpointed after the writer. An interrupted outcome
        # checkpoint can safely recompute a frame already committed by writer.
        todo=iter(sorted([r for r in rows if r['unit_id'] not in completed],key=lambda r:-r['n_res']))
        with ProcessPoolExecutor(args.workers,initializer=initialise,initargs=([str(p) for p in model_paths],options)) as pool:
            pending={pool.submit(one,r) for r in [next(todo,None) for _ in range(args.workers*2)] if r is not None}
            while pending:
                done,pending=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    result,blob=future.result()
                    if blob is not None and result['unit_id'] not in writer.ids:
                        writer.add_encoded(result['unit_id'],blob,result['raw_bytes'],summary=dict(source=shard['source'],**result['dims']))
                    elif blob is not None:
                        previous=next(r for r in writer.rows if r['id']==result['unit_id'])
                        if previous['sha256']!=result['frame_sha256']:raise ValueError('Recomputed committed frame differs')
                    results.append(outcome_row(result))
                    if len(results)%32==0:
                        writer.checkpoint();atomic_json(checkpoint,results)
                        atomic_json(root/'progress.json',dict(processed=len(results),total=len(rows),
                            counts=dict(Counter(r['status'] for r in results)),wall_s=time.monotonic()-started))
                    row=next(todo,None)
                    if row is not None:pending.add(pool.submit(one,row))
        writer.checkpoint();atomic_json(checkpoint,results)
        expected=[r['unit_id'] for r in results if r['status']=='built']
        if len(results)!=len(rows) or len({r['unit_id'] for r in results})!=len(rows):raise ValueError('Shard outcomes incomplete')
        manifest=writer.finish(expected_ids=expected)
    finish_shard(root,shard,rows,results,manifest,started)


def finish_shard(root,shard,rows,results,manifest,started):
    pq.write_table(pa.Table.from_pylist(results),root/'outcomes.parquet',compression='zstd')
    receipt=dict(status='shard_complete',inventory_sha256=shard['sha256'],units=len(rows),views=manifest['records'],
        counts=dict(Counter(r['status'] for r in results)),payload_bytes=manifest['compressed_bytes'],
        processing_errors=sum(r['status']=='native_or_build_error' for r in results),wall_s=time.monotonic()-started,
        views_manifest_sha256=digest(root/'manifest.json'),outcomes_sha256=digest(root/'outcomes.parquet'))
    atomic_json(root/'complete.json',receipt);print(json.dumps(receipt,indent=2),flush=True)
    if receipt['processing_errors']:raise RuntimeError('Shard has explicit processing errors; full publication is held')


def validate_frame(expected,run):
    def check(frame,row):
        metadata,arrays=frame['metadata'],frame['arrays'];native=expected[row['id']]
        outcome=native['_outcome']
        if row['sha256']!=outcome['frame_sha256'] or metadata['mapping_receipt_sha256']!=outcome['mapping_receipt_sha256']:
            raise ValueError('Prediction frame or mapping differs from its outcome audit')
        if metadata['donor_artifacts']!=json.loads(outcome['donors_json']):raise ValueError('Prediction donors differ')
        if metadata['unit_id']!=row['id'] or metadata['native_context_sha256']!=native['native_context_sha256']:
            raise ValueError('Native context mismatch')
        if metadata['membership_sha256']!=run['membership_sha256'] or metadata['policy_sha256']!=run['policy_sha256']:
            raise ValueError('Membership or policy mismatch')
        if not metadata['donor_artifacts'] or any(k in arrays for k in ['labels','targets','train_mask','eval_mask']):
            raise ValueError('Missing prediction provenance or unexpected supervision')
        if len(arrays['nodes'])!=native['n_res'] or len(arrays['query_residue'])!=native['expected_dims']['q']:
            raise ValueError('Prediction shape changed native identity')
        if not arrays['alt_ok'].any() or not np.isfinite(arrays['backbone']).all():raise ValueError('Invalid prediction coordinates')
        from pkatrain.production_native import augmentation_guard
        label='qualified-release';cid=native['id']
        route=dict(recipient_unit_id=row['id'],recipient_context_sha256=native['native_context_sha256'],donor_kind='prediction',
            prediction_policy='recipient-native-scope-v1',frame_sha256=row['sha256'],donor_artifacts=metadata['donor_artifacts'],
            mapping_receipt_sha256=metadata['mapping_receipt_sha256'],membership_sha256=run['membership_sha256'])
        policy=dict(schema_version=2,membership_sha256=run['membership_sha256'],unit_roles={row['id']:native['operational_role']},records={label:{cid:route}})
        native_row=dict(id=cid,operational_role=native['operational_role'],native_coordinate_sha256=native['native_context_sha256'])
        why=augmentation_guard(dict(dataset=native['source'],augmentation_role_policy=policy),native_row)(label,cid,None,
            dict(arrays,_afdb_metadata=dict(metadata,frame_sha256=row['sha256'])))
        if why is not None:raise ValueError('Prediction guard rejected final frame: '+why)
        if native['source']=='pkpdb' and native['stratum']=='published_abag_component':
            if {d['chain'] for d in metadata['donor_artifacts']}!={c['chain'] for c in native['chains']}:
                raise ValueError('Partial substitution of an unresolved antibody assembly')
    return check


def finalize(args):
    require_compute(threads=2);run=checked_run(args.root)
    selected=[s for s in run['shards'] if s['source']==args.source]
    workers=[];outcomes=[];expected={}
    for shard in selected:
        root=args.root/'views'/args.source/'workers'/f"{shard['index']:04d}"
        receipt=read(root/'complete.json')
        if receipt['processing_errors'] or receipt['inventory_sha256']!=shard['sha256']:raise ValueError('Unqualified shard')
        if digest(root/'outcomes.parquet')!=receipt['outcomes_sha256'] or digest(root/'manifest.json')!=receipt['views_manifest_sha256']:
            raise ValueError('Shard outcome or publication changed')
        outcomes+=pq.read_table(root/'outcomes.parquet').to_pylist()
        for row in pq.read_table(shard['path']).to_pylist():expected[row['unit_id']]=row
        workers.append(root)
    if len(outcomes)!=len(expected) or {r['unit_id'] for r in outcomes}!=set(expected):raise ValueError('Native owners missing from release audit')
    for outcome in outcomes:expected[outcome['unit_id']]['_outcome']=outcome
    ids=sorted(r['unit_id'] for r in outcomes if r['status']=='built')
    path=args.root/'views'/args.source
    manifest=finalize_workers(path,workers,dict(kind=KIND,source=args.source,run_sha256=digest(args.root/'run.json'),
        membership_sha256=run['membership_sha256'],policy_sha256=run['policy_sha256'],release_active=False,pilot_only=run['canary']),
        expected_ids=ids,check_record=validate_frame(expected,run),file_limit=5000)
    pq.write_table(pa.Table.from_pylist(outcomes),path/'outcomes.parquet',compression='zstd')
    atomic_json(path/'summary.json',dict(status='full_source_views_verified',source=args.source,units=len(expected),views=len(ids),
        counts=dict(Counter(r['status'] for r in outcomes)),payload_bytes=manifest['compressed_bytes'],
        release_active=False,manifest_sha256=digest(path/'manifest.json')))
    print(json.dumps(read(path/'summary.json'),indent=2),flush=True)


def publish(args):
    """Create qualified, inactive routing overlays; never activate training."""
    require_compute(threads=2);run=checked_run(args.root)
    from pkatrain.loading import BucketPolicy
    members=pq.read_table(Path(run['native_root'])/'pools-v2/membership.parquet').to_pylist()
    roles={r['unit_id']:r['operational_role'] for r in members};summaries={};shared={}
    destination=args.root/'routes';destination.mkdir(exist_ok=True)
    for source in ['pinder','sabdab','pkpdb']:
        path=args.root/'views'/source;summary=read(path/'summary.json')
        if summary['status']!='full_source_views_verified' or summary['manifest_sha256']!=digest(path/'manifest.json'):
            raise ValueError('Source verification incomplete')
        outcomes=pq.read_table(path/'outcomes.parquet').to_pylist()
        overlay=read(Path(run['native_root'])/'candidate-manifests-v2'/(source+'.json'))
        routes={};records={r['id']:r for r in overlay['records']};capacity_rows=copy.deepcopy(records)
        store=AugmentationStore(path)
        try:
            indexed={r['id']:r for r in store.rows}
            for result in outcomes:
                if result['status']!='built':continue
                uid=result['unit_id'];cid=uid.split(':',1)[1];row=records[cid];frame=indexed[uid]
                donors=json.loads(result['donors_json'])
                for donor in donors:shared.setdefault(donor['donor_id']+':'+donor['model_sha256'],set()).add(row['operational_role'])
                routes[cid]=dict(recipient_unit_id=uid,recipient_context_sha256=row['native_coordinate_sha256'],donor_kind='prediction',
                    prediction_policy='recipient-native-scope-v1',frame_sha256=result['frame_sha256'],donor_artifacts=donors,
                    mapping_receipt_sha256=result['mapping_receipt_sha256'],membership_sha256=run['membership_sha256'])
                if frame['sha256']!=result['frame_sha256']:raise ValueError('Final frame differs from route')
                for key in ['k','sk']:capacity_rows[cid][key]=max(row[key],frame['summary'][key])
            policy=BucketPolicy.from_json(overlay['bucket_policy'])
            overlay.update(augmentation_role_policy=dict(schema_version=2,membership_sha256=run['membership_sha256'],unit_roles=roles,
                records={str(path):routes},prediction_policy='recipient-native-scope-v1'),
                capacities=policy.capacities(list(capacity_rows.values())),release_active=False,pilot_only=run['canary'],
                alternate_release_manifest_sha256=digest(path/'manifest.json'))
            atomic_json(destination/(source+'.json'),overlay)
            summaries[source]=dict(summary,qualified_routes=len(routes),route_manifest_sha256=digest(destination/(source+'.json')))
        finally:store.close()
    if sum(r['units'] for r in summaries.values())!=run['units']:raise ValueError('Full native population audit incomplete')
    receipt=dict(status='canary_release_verified_inactive' if run['canary'] else 'full_releases_verified_inactive',units=run['units'],datasets=summaries,all_compute_on_coulson=True,
        shared_prediction_artifacts_across_roles=sum(len(x)>1 for x in shared.values()),
        release_active=False,training_activated=False,canary=run['canary'],run_sha256=digest(args.root/'run.json'))
    atomic_json(args.root/'completion.json',receipt);atomic_json(args.root/'status.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare')
    for name in ['root','census','runtime','audit','native-root','legacy-manifest']:q.add_argument('--'+name,type=Path,required=True)
    q.add_argument('--archive',type=Path,action='append',default=[]);q.add_argument('--prior-cache',type=Path,action='append',default=[])
    q.add_argument('--authorized',action='store_true');q.add_argument('--canary',action='store_true');q.add_argument('--shard-units',type=int,default=1024)
    q.add_argument('--workers',type=int,default=16);q.set_defaults(run=prepare)
    q=sub.add_parser('fetch');q.add_argument('--root',type=Path,required=True);q.add_argument('--phase',choices=['cached','new'],required=True)
    q.add_argument('--workers',type=int,default=4);q.set_defaults(run=fetch)
    q=sub.add_parser('audit');q.add_argument('--root',type=Path,required=True);q.set_defaults(run=audit)
    q=sub.add_parser('build');q.add_argument('--root',type=Path,required=True);q.add_argument('--shard',type=int);q.add_argument('--workers',type=int,default=11);q.set_defaults(run=build)
    q=sub.add_parser('finalize');q.add_argument('--root',type=Path,required=True);q.add_argument('--source',choices=['pinder','sabdab','pkpdb'],required=True);q.set_defaults(run=finalize)
    q=sub.add_parser('publish');q.add_argument('--root',type=Path,required=True);q.set_defaults(run=publish)
    args=p.parse_args();args.run(args)
