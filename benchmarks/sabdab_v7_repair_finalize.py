"""Audit repair, review native duplicates, write inactive pools and packed graphs."""
from __future__ import annotations
import argparse,collections,copy,csv,io,itertools,json,os,shutil,tempfile,time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pkabench.runtime import atomic_json,digest,require_compute
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter,decode
from pkabench.sabdab_repair import load_frame,atomkey,positions_numbering,cif_bytes
from sabdab_v7_repair_build import ROOT,AUDIT,H,read
from sabdab_v7_ownership import select_representatives

OLD=H/'_runtime/sabdab-v7-native-training-v1'


def write_rows(path,rows):
    if not rows:
        pq.write_table(pa.table({'unit_id':pa.array([],type=pa.string())}),path,compression='zstd');return
    cols=sorted({k for r in rows for k in r})
    pq.write_table(pa.Table.from_pylist([{k:r.get(k) for k in cols} for r in rows]),path,compression='zstd')


def collect(kind,shards,target_name=None):
    target=ROOT/(target_name or kind+'-packed');workers=[ROOT/kind/f'{i:03d}' for i in range(shards)]
    if (target/'manifest.json').exists():return AugmentationStore(target)
    provenance=dict(policy='sabdab-v7-repair-v1',release_active=False,workers={str(p):digest(p/'manifest.json') for p in workers})
    ids=[]
    with ReleaseWriter(target,provenance,zstd_level=1) as w:
        for path in workers:
            with AugmentationStore(path) as s:
                for row in s.rows:
                    uid=row['id'];ids.append(uid)
                    if uid in w.ids:continue
                    blob=os.pread(s.fds[row['shard']],row['bytes'],row['offset'])
                    payload=decode(blob,max_output_size=row['raw_bytes'])
                    w.add(uid,payload['metadata'],payload['arrays'],summary=row['summary'])
        w.finish(expected_ids=ids)
    return AugmentationStore(target)


def summarize_validation(store):
    rows=[];failures=[];qc=[]
    for r in store.rows:
        md=store.raw(r['id'])['metadata'];result=md['result']
        if result['status']=='failed':failures.append(result);continue
        qc.append(result)
        for e in result['validation_errors']:rows.append(dict(unit_id=r['id'],operational_role=result['operational_role'],**e))
    write_rows(ROOT/'validation-errors.parquet',rows);write_rows(ROOT/'validation-failures.parquet',failures)
    groups=collections.defaultdict(list)
    for r in rows:
        for subset in ['all']+(['interface'] if r['interface'] else []):groups[r['model'],r['state'],r['group'],r['category'],subset].append(r)
    table=[]
    for (model,state,group,category,subset),rr in sorted(groups.items()):
        values=np.asarray([r['abs_dpKa'] for r in rr]);table.append(dict(model=model,state=state,group=group,category=category,subset=subset,
            n_sites=len(rr),n_complexes=len({r['unit_id'] for r in rr}),mean=float(values.mean()),median=float(np.median(values)),p95=float(np.quantile(values,.95)),maximum=float(values.max())))
    plan={s['unit_id']:s for s in read(ROOT/'validation-plan.json')['specs']}
    length_counts=collections.defaultdict(collections.Counter)
    for row in store.rows:
        spec=plan[row['id']];length_counts[spec['gap_kind']+':'+str(spec['gap_length'])][row['summary']['status']]+=1
    atomic_json(ROOT/'validation-summary.json',dict(by_defect={k:dict(v) for k,v in length_counts.items()},attempted=len(store.rows),completed=len(qc),failed=len(failures),table=table,
        roles=dict(collections.Counter(r['operational_role'] for r in qc)),noise_comparison='No intrinsic pKAI label-noise estimate recorded in the native build; deterministic protocol. long-gap-v1 used upper bootstrap p95 error <0.1 pKa, not intrinsic model noise.',release_active=False))
    return qc


REVIEW_NATIVE=REVIEW_DATA=None

def review_initialise(native,data,cpus):
    global REVIEW_NATIVE,REVIEW_DATA
    import multiprocessing
    index=(multiprocessing.current_process()._identity[-1]-1)%len(cpus)
    os.sched_setaffinity(0,{cpus[index]})
    REVIEW_NATIVE=AugmentationStore(native);REVIEW_DATA=AugmentationStore(data)
    review_context.cache_clear()

@lru_cache(maxsize=64)
def review_context(uid):
    f=REVIEW_NATIVE.raw(uid);md=f['metadata'];a,_=load_frame(dict(arrays=f['arrays'],metadata={}));a,ren=positions_numbering(a,md)
    frame=REVIEW_DATA.raw(uid);payload=frame['metadata'];new={k:payload[k] for k in ['labels','sites','true_termini']};sides=md['structure']['side_by_chain']
    import biotite.structure as struc
    sig={c:(sides[c],tuple(str(a.res_name[i]) for i in struc.get_residue_starts(a) if str(a.chain_id[i])==c)) for c in sides}
    repaired,_=load_frame(dict(arrays=frame['arrays'],metadata={}))
    def ordinal(atoms):
        counts=collections.Counter();keys={}
        for i in struc.get_residue_starts(atoms):
            k=atomkey(atoms[i])[:3];counts[k[0]]+=1;keys[k]=(k[0],counts[k[0]],'')
        return keys
    return a,None,new,sig,ordinal(a),repaired,ordinal(repaired)

def review_pair(pair):
    left,right=pair
    a,am,x,sa,na,xa,ra=review_context(left);b,bm,y,sb,nb,ya,rb=review_context(right)
    if collections.Counter(sa.values())!=collections.Counter(sb.values()):return None
    buckets=collections.defaultdict(list)
    for c,sig in sa.items():buckets[sig].append(c)
    options=[]
    for sig,cc in buckets.items():
        dd=[c for c,v in sb.items() if v==sig]
        options.append([dict(zip(cc,p)) for p in itertools.permutations(dd)])
    proof=None
    for maps in itertools.product(*options):
        mapping={k:v for m in maps for k,v in m.items()}
        def key(k):
            c,n,i=ra[k[:3]];return (mapping[c],n,i,*k[3:])
        def rightkey(k):return (*rb[k[:3]],*k[3:])
        aa={(mapping[na[atomkey(z)[:3]][0]],na[atomkey(z)[:3]][1],'',str(z.atom_name),str(z.res_name)):z.coord for z in a}
        bb={(*nb[atomkey(z)[:3]],str(z.atom_name),str(z.res_name)):z.coord for z in b}
        if aa.keys()!=bb.keys():continue
        order=sorted(bb);xx=np.asarray([aa[k] for k in order],float);yy=np.asarray([bb[k] for k in order],float)
        xx-=xx.mean(0);yy-=yy.mean(0);u,_,vh=np.linalg.svd(xx.T@yy);fix=np.eye(3);fix[-1,-1]=np.linalg.det(u@vh)
        dd=np.linalg.norm(xx@(u@fix@vh)-yy,axis=1);rmsd=float(np.sqrt(np.mean(dd**2)));maximum=float(dd.max())
        if rmsd>.002 or maximum>.005:continue
        real=lambda md:{(t['chain'],t['number'],t['insertion'],t['group']) for t in md['true_termini']}
        terminal={key(k) for k in real(x)}=={rightkey(k) for k in real(y)}
        mask=lambda md:{(s['chain'],s['resnum'],s['icode'],s['group']):(s['train_mask'],s['eval_mask'],s['interface']) for s in md['sites']}
        same_mask={key(k):v for k,v in mask(x).items()}=={rightkey(k):v for k,v in mask(y).items()}
        # Whole repaired chemical atom inventory, independent of target values.
        chemical={key(atomkey(z))+(str(z.res_name),) for z in xa}=={rightkey(atomkey(z))+(str(z.res_name),) for z in ya}
        target_keys=True;maxdiff=0.
        for model in ['pkai','pkai_plus']:
            for state in ['AB','A','B']:
                av={key(tuple(r[:4])):r[4] for r in x['labels'][model][state]};bv={rightkey(tuple(r[:4])):r[4] for r in y['labels'][model][state]}
                target_keys &= av.keys()==bv.keys()
                if av.keys()==bv.keys() and av:maxdiff=max(maxdiff,max(abs(av[k]-bv[k]) for k in av))
        redundant=bool(terminal and same_mask and chemical and target_keys)
        proof=dict(unit_id=left,peer=right,redundant_native_copy=redundant,exact_teacher_equivalence=False,
            native_rmsd_A=rmsd,native_max_atom_error_A=maximum,same_true_termini=terminal,same_query_masks=same_mask,
            same_teacher_chemistry=chemical,same_target_keys=target_keys,max_teacher_target_difference=maxdiff,
            chain_map=[dict(left=k,right=v) for k,v in mapping.items()])
        if redundant:break
    return proof

def review(store):
    scope_holds={r['unit_id'] for r in read(AUDIT/'scope-holds.json')['records']}
    write_rows(ROOT/'scope-holds-preserved.parquet',read(AUDIT/'scope-holds.json')['records'])
    qualified=[r['id'] for r in store.rows if r['summary'].get('status')=='qualified' and r['id'] not in scope_holds]
    groups=collections.defaultdict(list)
    for uid in qualified:
        r=store.by_id[uid]['summary'];groups[(uid.split('_')[1],str(r['native_component']),r['operational_role'])].append(uid)
    proofs=[]
    pairs=[pair for _,ids in sorted(groups.items()) for pair in itertools.combinations(sorted(ids),2)]
    cpus=sorted(os.sched_getaffinity(0))[1:]
    with ProcessPoolExecutor(16,initializer=review_initialise,initargs=(AUDIT/'sabdab/prepared',store.path,cpus)) as pool:
        for count,proof in enumerate(pool.map(review_pair,pairs,chunksize=8),1):
            if proof:proofs.append(proof)
            if count%128==0:atomic_json(ROOT/'duplicate-progress.json',dict(compared=count,total=len(pairs)))
    chosen=select_representatives(set(qualified),proofs)
    for uid in sorted(scope_holds):
        if uid in store.by_id:chosen[uid]=dict(unit_id=uid,representative_id=uid,membership_action='withhold_original_scope_unassessed',teacher_reuse_allowed=False,group_members=[uid])
    write_rows(ROOT/'duplicate-pair-checks.parquet',proofs);write_rows(ROOT/'duplicate-membership.parquet',list(chosen.values()))
    atomic_json(ROOT/'duplicate-policy.json',dict(original_policy_sha256=digest(OLD/'ownership/policy.json'),
        policy='v7-native-copy-representatives-v1',native_heavy_atom_rmsd_max_A=.002,native_heavy_atom_max_error_A=.005,
        grouping='complete-link, lexicographic representative, same parent PDB/published component/role',
        require='same repaired entire chemistry, biological sides, true termini, qualified masks, teacher target keys',
        teacher_cache_aliases_claimed=False,values_used_to_select=False,pair_checks=len(proofs)))
    return chosen


def preserve_class_c(store,decisions):
    """The brief explicitly withholds the original long-gap-only excluded cohort."""
    path=ROOT/'class-C-holds.json'
    if path.exists():holds=read(path)['records']
    else:
        original={r['unit_id']:r for r in pq.read_table(AUDIT/'sabdab/units.parquet').to_pylist()}
        holds=[]
        with AugmentationStore(AUDIT/'sabdab/prepared') as native:
            for row in store.rows:
                uid=row['id']
                if row['summary']['status']!='qualified' or original[uid]['eligibility_status']!='no_qualified_interface_geometry':continue
                frame=native.raw(uid);md=frame['metadata'];iface=[s for s in md['sites'] if s['interface'] and s['group']!='ARG'];rules={s['gap_rule'] for s in iface}
                if 'near_unrepaired_native_atoms' in rules or rules&{'near_gap','near_gap_short_tail_pkai'} or not rules&{'near_long_gap','untested_long_gap'}:continue
                atoms,_=load_frame(dict(arrays=frame['arrays'],metadata={}));_,renumber=positions_numbering(atoms,md)
                new=store.raw(uid)['metadata'];newsites={(s['chain'],s['resnum'],s['icode'],s['group']):s for s in new['sites']}
                oldsites={(s['chain'],renumber[(s['chain'],s['resnum'],s['icode'])],'',s['group']):s for s in md['sites']}
                protected=[k for k,s in oldsites.items() if s['gap_rule'] in {'near_long_gap','untested_long_gap'}]
                assert all(not newsites[k]['train_mask'] and not newsites[k]['eval_mask'] for k in protected)
                mask='train_mask' if row['summary']['operational_role']=='train' else 'eval_mask'
                gained=[dict(key=list(k),provenance=s['provenance'],gap_rule=s['gap_rule'],old_gap_rule=oldsites.get(k,{}).get('gap_rule'),
                    partner_distance_A=s['partner_distance_A']) for k,s in newsites.items() if s[mask] and s['interface']]
                holds.append(dict(unit_id=uid,operational_role=row['summary']['operational_role'],original_class='C',
                    reason='Brief requires original long-gap-only excluded class C to stay excluded',long_gap_exclusions_preserved=len(protected),
                    new_qualified_interface_sites=gained,previous_membership_action=decisions.get(uid,{}).get('membership_action')))
        atomic_json(path,dict(policy='preserve original class C exclusion as explicitly requested; physical short-gap repair and site masks unchanged',records=holds,release_active=False))
    for r in holds:
        uid=r['unit_id'];decisions[uid]=dict(unit_id=uid,representative_id=uid,membership_action='withhold_original_long_gap_class_C',
            teacher_reuse_allowed=False,group_members=[uid])
    write_rows(ROOT/'duplicate-membership.parquet',list(decisions.values()))
    return decisions


def pools(store,decisions):
    from pkabench.training_pools import min_fractions,rank,SEED
    previous=pq.read_table(OLD/'pools-v2/membership.parquet').to_pylist();out=ROOT/'pool-v7-repair-v1';out.mkdir(exist_ok=True)
    authority=H/'jax-Ka-sabdab-repair/config/v7-split-authority-v2.json'
    assignments={r['unit_id']:r for r in pq.read_table(AUDIT/'rescope/proposed-assignments.parquet').to_pylist()}
    units={r['unit_id']:r for r in pq.read_table(H/'_runtime/sabdab-v7-roles-v2/audit/units.parquet').to_pylist()}
    component_group={}
    for r in previous:
        for c in r['matched_components']:
            if c in component_group and component_group[c]!=r['group']:raise ValueError('Frozen operational component group inconsistent')
            component_group[c]=r['group']
    rows=[r for r in previous if r['source']!='sabdab'];new=[]
    for uid,d in sorted(decisions.items()):
        if d['membership_action']!='include_native':continue
        r=store.by_id[uid]['summary'];old=units[uid];a=assignments[uid];role=r['operational_role']
        if a['operational_role']!=role:raise ValueError('Repair changed split authority')
        components=a['matched_components'];groups={component_group[c] for c in components if c in component_group}
        if len(groups)>1:raise ValueError('Recovered record would bridge frozen operational groups')
        group=next(iter(groups)) if groups else 'published:'+min(components)
        new.append(dict(unit_id=uid,id=uid.split(':',1)[1],source='sabdab',operational_role=role,group=group,
            stratum='published_abag_component',group_stratum='published_abag_component',n_res=r['n_res'],matched_components=components,
            native_source_split=old['native_split'],native_component=old['native_component'],source_groups=old['source_groups'],release_active=False))
    # Freeze group fractions as well as the explicitly immutable non-SAbDab rows.
    # New published groups enter between the original seeded-hash rank anchors.
    import bisect
    frozen={r['group']:r['min_fraction'] for r in previous if r['operational_role']=='train'}
    strata={r['group']:r['stratum'] for r in previous+new if r['operational_role']=='train'}
    ranked=dict(frozen)
    for stratum in sorted(set(strata.values())):
        anchors=sorted((rank(g,SEED,'pool-v7-native-v1'),frozen[g]) for g in frozen if strata[g]==stratum)
        hashes=[h for h,f in anchors];bins=collections.defaultdict(list)
        for g in sorted(strata):
            if strata[g]==stratum and g not in frozen:bins[bisect.bisect_left(hashes,rank(g,SEED,'pool-v7-native-v1'))].append(g)
        for position,gg in bins.items():
            gg.sort(key=lambda g:rank(g,SEED,'pool-v7-native-v1'))
            lo=anchors[position-1][1] if position else 0.;hi=anchors[position][1] if position<len(anchors) else 1.
            for i,g in enumerate(gg,1):ranked[g]=lo+(hi-lo)*i/(len(gg)+1)
    for r in new:r['min_fraction']=round(ranked[r['group']],9) if r['operational_role']=='train' else None
    rows+=new
    if {r['group'] for r in rows if r['operational_role']=='train'}&{r['group'] for r in rows if r['operational_role']=='validation'}:raise ValueError('Group split overlap')
    # Existing non-SAbDab membership/fractions and exact TSV bytes are immutable.
    for source in ['pinder','pkpdb']:
        assert [r for r in rows if r['source']==source]==[r for r in previous if r['source']==source]
        for suffix in ['', '-val']:shutil.copyfile(OLD/'pools-v2'/(source+suffix+'.tsv'),out/(source+suffix+'.tsv'))
    from sabdab_v7_training_pools import write_tsv
    for suffix,role in [('', 'train'),('-val','validation')]:write_tsv(out/('sabdab'+suffix+'.tsv'),[r for r in new if r['operational_role']==role])
    write_rows(out/'membership.parquet',rows)
    summary=dict(version='pool-v7-repair-v1',release_active=False,roles_unchanged=True,authority_sha256=digest(authority),
        pinder_pkpdb_rows_identical=True,counts={s:dict(collections.Counter(r['operational_role'] for r in rows if r['source']==s)) for s in ['pinder','pkpdb','sabdab']},
        fraction_0p5=dict(collections.Counter(r['source'] for r in rows if r['operational_role']=='train' and r['min_fraction']<=.5+1e-12)),
        rank_policy='original seeded hash, salt and existing group fractions frozen; novel SAbDab groups interpolated between original stratum rank anchors to preserve every PINDER/pKPDB entry')
    atomic_json(out/'summary.json',summary);return rows



GRAPH_INPUT=None

def graph_one(task):
    row,path=task
    from pkatrain import production_graphs as pg
    from pkatrain.native_paired_graph import build
    from jaxpropka.topology import load_topology
    global GRAPH_INPUT
    if GRAPH_INPUT is None or str(GRAPH_INPUT.path)!=str(path):
        if GRAPH_INPUT is not None:GRAPH_INPUT.close()
        GRAPH_INPUT=AugmentationStore(path)
    fields=pg.FIELDS['pinder'];store=GRAPH_INPUT
    uid=row['unit_id'];frame=store.raw(uid);md=frame['metadata'];atoms,_=load_frame(frame);top=load_topology(atoms,gap_policy='cap',freeze_disulfides=True)
    from sabdab_v7_native_scope import atom_signature
    if atom_signature(atoms)!=md['label_structure_sha256']:raise ValueError('Graph and teacher structures differ')
    real=[(r['chain'],r['number'],r['insertion'],r['group']) for r in md['true_termini']]
    split='train' if row['operational_role']=='train' else 'val'
    graph,detail=build(top,md['structure']['side_by_chain'],md['sites'],md['labels'],real,split,node_termini=(top.nterm,top.cterm))
    if graph is None:raise ValueError('Qualified record failed graph build: '+uid)
    for field in fields:
        if graph[field].dtype.kind=='f' and not np.isfinite(graph[field]).all():raise ValueError('Nonfinite graph field '+field+': '+uid)
    cid=row['id'];blob=pg.encode(graph,fields,level=1)
    types={f:graph[f].dtype.str for f in fields}
    record=dict(id=cid,split=split,n=top.n_residues,k=graph['neighbors'].shape[1],q=len(graph['query_residue']),s=len(graph['site_residue']),sk=graph['site_neighbors'].shape[1],component_id=row['group'],arrays_sha256=pg.arrays_digest(graph,fields),**detail)
    meta=md['structure'];pin=dict(source='sabdab',source_native_id=cid,native_source_split=meta['native_source_split'],
        native_component=meta['native_component'],operational_role=row['operational_role'],input_scope_id=meta['policy'],
        preparation_sha256=meta['preparation_sha256'],native_coordinate_sha256=md['label_structure_sha256'],
        teacher_frame_sha256=store.by_id[uid]['sha256'],supervision_scope_policy=meta['antibody_scope']['policy'],
        operational_group=row['group'],residue_side=frame['arrays']['side'].tolist(),physical_chain_index=top.chain_index.tolist(),
        query_provenance=[s['provenance'] for s in md['sites'] if s['train_mask' if split=='train' else 'eval_mask']],
        query_functional_atoms_rebuilt=[s['functional_atoms_rebuilt'] for s in md['sites'] if s['train_mask' if split=='train' else 'eval_mask']],
        coordinate_provenance='repaired_native',repair_policy='sabdab-v7-repair-v1',
        original_native_coordinate_sha256=md['original_native_coordinate_sha256'],release_active=False)
    return record,types,blob,pin


def graph_build(store,rows):
    from pkatrain import production_graphs as pg,production_loading as pl
    from pkatrain.native_paired_graph import build
    from pkatrain.loading import BucketPolicy,LoaderConfig
    from jaxpropka.topology import load_topology
    selected=sorted([r for r in rows if r['source']=='sabdab'],key=lambda r:r['id']);root=ROOT/'graphs';out=pg.output(root,'sabdab');out.mkdir(parents=True,exist_ok=True)
    fields=pg.FIELDS['pinder'];records=[];pins={};positions={};dtypes=None
    with tempfile.TemporaryFile(dir='/tmp') as spool:
        from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
        with ProcessPoolExecutor(16) as pool:
            todo=iter(selected);pending=set()
            for _ in range(32):
                row=next(todo,None)
                if row:pending.add(pool.submit(graph_one,(row,str(store.path))))
            while pending:
                done,pending=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    record,types,blob,pin=future.result();cid=record['id']
                    if dtypes is not None and dtypes!=types:raise ValueError('Inconsistent graph dtype')
                    dtypes=types;records.append(record);pins[cid]=pin
                    positions[cid]=(spool.tell(),len(blob));spool.write(blob)
                    if len(records)%100==0:atomic_json(ROOT/'graph-progress.json',dict(done=len(records),total=len(selected)))
                    row=next(todo,None)
                    if row:pending.add(pool.submit(graph_one,(row,str(store.path))))
        records.sort(key=lambda r:r['id'])
        def blobs():
            for r in records:
                start,size=positions[r['id']];spool.seek(start);yield spool.read(size)
        atomic_json(out/'ids.json',dict(ids=[[r['id'],r['split']] for r in records]))
        pg._write_store(out,'sabdab',records,dtypes,blobs(),{},4,fields=fields,data_kind='paired',zstd_level=1)
    policy=BucketPolicy((256,512,768,1024,1536),(4,2,2,1,1))
    manifest=pl.build_manifest(root,'sabdab',policy,4,pool_path=ROOT/'pool-v7-repair-v1/sabdab.tsv',data_kind='paired',record_provenance=pins)
    manifest['augmentation_role_policy']=dict(schema_version=1,records={},unit_roles={r['unit_id']:r['operational_role'] for r in rows})
    manifest['release_active']=False
    atomic_json(out/pl.MANIFEST,manifest)
    candidate=ROOT/'pool-v7-repair-v1/candidate.json';old=read(OLD/'candidate-manifests-v2/candidate.json')
    old.update(version='pool-v7-repair-v1',release_active=False,pool_summary_sha256=digest(ROOT/'pool-v7-repair-v1/summary.json'))
    for entry in old['sources']:
        if entry['dataset']=='sabdab':entry.update(manifest=str(out/pl.MANIFEST),manifest_sha256=digest(out/pl.MANIFEST))
        else:
            copy_to=ROOT/'pool-v7-repair-v1'/(entry['dataset']+'-manifest.json')
            shutil.copyfile(entry['manifest'],copy_to)
            assert digest(copy_to)==entry['manifest_sha256']
            entry['manifest']=str(copy_to)
    atomic_json(candidate,old)
    import subprocess
    loader_python=H/'_runtime/jax-Ka/pkabench/envs/ogqt-main-7c3e3e9/bin/python'
    subprocess.run([str(loader_python),str(Path(__file__).with_name('sabdab_v7_repair_loader.py')),
        '--manifest',str(out/pl.MANIFEST),'--release',str(store.path),'--output',str(ROOT/'loader-check.json')],check=True)
    return manifest


def audit(store,decisions,poolrows):
    native=AugmentationStore(AUDIT/'sabdab/prepared');old={r['unit_id']:r for r in pq.read_table(AUDIT/'sabdab/units.parquet').to_pylist()}
    kept={r['unit_id'] for r in pq.read_table(OLD/'pools-v2/membership.parquet').to_pylist() if r['source']=='sabdab'}
    site_rows=[];flags=collections.Counter();recovered=collections.Counter();classes=collections.Counter();failures=[];qc=[]
    included={u for u,d in decisions.items() if d['membership_action']=='include_native'}
    for row in store.rows:
        uid=row['id'];r=row['summary'];baseline=old[uid];before=native.raw(uid)['metadata'];role=baseline['operational_role'];mask='train_mask' if role=='train' else 'eval_mask'
        iface=[s for s in before['sites'] if s['interface'] and s['group']!='ARG'];rs={s['gap_rule'] for s in iface}
        cls='A' if 'near_unrepaired_native_atoms' in rs else 'B' if rs&{'near_gap','near_gap_short_tail_pkai'} else 'C' if rs&{'near_long_gap','untested_long_gap'} else 'D' if 'usable' in rs else 'E'
        if baseline['eligibility_status']=='no_qualified_interface_geometry':
            classes[cls]+=1
            if uid in included:recovered[cls]+=1
        if r['status']=='failed':
            failures.append(r)
            if uid in kept:site_rows.append(dict(unit_id=uid,operational_role=role,kept_after_repair=False,before=sum(bool(s[mask]) for s in iface),after=None,after_pool=0,repair_status=r['status'],error=r.get('error')))
            continue
        md=store.raw(uid)['metadata'];qc.append(r)
        if uid in kept:
            site_rows.append(dict(unit_id=uid,operational_role=role,kept_after_repair=uid in included,
                before=sum(bool(s[mask]) for s in iface),after=sum(s[mask] and s['interface'] for s in md['sites'] if s['group']!='ARG'),
                after_pool=sum(s[mask] and s['interface'] for s in md['sites'] if s['group']!='ARG') if uid in included else 0,repair_status=r['status'],error=None))
        if uid in included:
            for s in md['sites']:
                if s[mask]:
                    flags[s['provenance']]+=1
                    if s['functional_atoms_rebuilt']:flags['functional_atoms_rebuilt']+=1
                    if s['interface']:flags['interface_'+s['provenance']]+=1
    write_rows(ROOT/'repair-failures.parquet',failures);write_rows(ROOT/'repair-qc.parquet',[{k:v for k,v in r.items() if k not in ('counts',)} for r in qc]);write_rows(ROOT/'kept-interface-sites.parquet',site_rows)
    before_rows=pq.read_table(OLD/'pools-v2/membership.parquet').to_pylist()
    prepared=collections.Counter(old[u]['operational_role'] for u in native.by_id)
    scope_holds={r['unit_id'] for r in read(AUDIT/'scope-holds.json')['records']}|{r['unit_id'] for r in read(ROOT/'class-C-holds.json')['records']}
    qualified=collections.Counter(r['summary'].get('operational_role') for r in store.rows if r['summary']['status']=='qualified' and r['id'] not in scope_holds)
    base_teacher=read(H/'_runtime/sabdab-v7-pkai-build-v1/full/summary.json')['by_role']
    funnel=[]
    for stage in ['prepared','qualifying','after_duplicate_review','fraction_0p5']:
        if stage=='prepared':a=b=dict(prepared)
        elif stage=='qualifying':a={k:v['qualified'] for k,v in base_teacher.items()};b=dict(qualified)
        else:
            def count(rows):return dict(collections.Counter(r['operational_role'] for r in rows if r['source']=='sabdab' and (stage!='fraction_0p5' or r['operational_role']=='validation' or r['min_fraction']<=.5+1e-12)))
            a,b=count(before_rows),count(poolrows)
        funnel.append(dict(stage=stage,current=a,repaired=b))
    delta=[r['after']-r['before'] for r in site_rows if r['kept_after_repair']]
    result=dict(prepared=len(native.by_id),attempted=len(store.rows),failed=len(failures),repair_success=sum(r.get('repair_needed',False) for r in qc),
        counts=dict(collections.Counter(r['summary']['status'] for r in store.rows)),site_flags=dict(flags),funnel=funnel,
        original_recovery_classes=dict(classes),recovered_after_review=dict(recovered),class_C_stays_excluded=not recovered['C'],
        original_kept_records=len(kept),original_kept_lost=len([r for r in site_rows if not r['kept_after_repair']]),
        original_kept_pool_interface_sites_before=sum(r['before'] for r in site_rows),original_kept_pool_interface_sites_after=sum(r['after_pool'] for r in site_rows),
        kept_interface_site_delta=dict(n=len(delta),mean=float(np.mean(delta)),median=float(np.median(delta)),total=int(sum(delta))),
        rmsd_quantiles_A=np.quantile([r['qc']['observed_heavy_rmsd_A'] for r in qc],[0,.5,.95,1]).tolist(),
        ab_ag_units_per_epoch_50pct=216+sum(r['source']=='sabdab' and r['operational_role']=='train' and r['min_fraction']<=.5+1e-12 for r in poolrows),
        release_active=False,masif='skipped; quartet recipe does not use MaSIF')
    atomic_json(ROOT/'repair-summary.json',result)



def write_provenance(store,poolrows):
    directory=ROOT/'provenance';directory.mkdir(exist_ok=True)
    included={r['unit_id'] for r in poolrows if r['source']=='sabdab'}
    schema=pa.schema([('unit_id',pa.string()),('operational_role',pa.string()),('biological_side',pa.string()),
        ('chain',pa.string()),('source_label_position',pa.int32()),('icode',pa.string()),('provenance',pa.string()),
        ('added_atoms',pa.list_(pa.string())),('in_repaired_pool',pa.bool_()),('coordinate_sha256',pa.string())])
    buffer=[];counts=collections.Counter();total=0
    with pq.ParquetWriter(directory/'residues.parquet',schema,compression='zstd') as writer:
        for row in store.rows:
            if row['summary']['status']=='failed':continue
            md=store.raw(row['id'])['metadata']
            true_cterm={(r['chain'],r['number'],r['insertion']) for r in md['true_termini'] if r['group']=='CTERM'}
            for r in md['residue_provenance']:
                if 'OXT' in r['added_atoms'] and (r['chain'],r['number'],r['insertion']) not in true_cterm:
                    raise ValueError('Artificial cap oxygen in repaired output: '+row['id'])
                buffer.append(dict(unit_id=row['id'],operational_role=md['result']['operational_role'],biological_side=md['structure']['side_by_chain'][r['chain']],
                    chain=r['chain'],source_label_position=r['number'],icode=r['insertion'],provenance=r['provenance'],added_atoms=r['added_atoms'],
                    in_repaired_pool=row['id'] in included,coordinate_sha256=md['label_structure_sha256']))
                counts[r['provenance']]+=1;total+=1
            if len(buffer)>=50000:writer.write_table(pa.Table.from_pylist(buffer,schema=schema));buffer=[]
        if buffer:writer.write_table(pa.Table.from_pylist(buffer,schema=schema))
    atomic_json(directory/'summary.json',dict(residues=total,counts=dict(counts),release_active=False))

def run(args):
    require_compute(threads=17)
    validation=collect('validation',args.validation_shards)
    if not (ROOT/'validation-summary.json').exists():summarize_validation(validation)
    validation.close()
    if read(ROOT/'validation-independent-verification.json')['status']!='passed':raise ValueError('Native validation replay not verified')
    store=collect('build',args.shards)
    with AugmentationStore(AUDIT/'sabdab/prepared') as original:
        if set(store.by_id)!=set(original.by_id) or len(store.rows)!=7480:raise ValueError('Repair output does not account for every prepared complex')
    if not (ROOT/'duplicate-membership.parquet').exists():decisions=review(store)
    else:decisions={r['unit_id']:r for r in pq.read_table(ROOT/'duplicate-membership.parquet').to_pylist()}
    decisions=preserve_class_c(store,decisions)
    rows=pools(store,decisions);audit(store,decisions,rows);write_provenance(store,rows);graph_build(store,rows)
    packed_dirs=[ROOT/'build-packed',ROOT/'graphs',ROOT/'pool-v7-repair-v1',ROOT/'provenance']
    files=[p for d in packed_dirs for p in d.rglob('*') if p.is_file()]
    atomic_json(ROOT/'bundle-size.json',dict(bytes=sum(p.stat().st_size for p in files),files=len(files),
        scope='packed repaired coordinates/provenance/labels + graphs + inactive pools; shared native PINDER/pKPDB stores already present required separately',
        shared_source_manifests={s:str(OLD/('candidate-manifests-v2/'+s+'.json')) for s in ['pinder','pkpdb']},release_active=False))
    store.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--shards',type=int,default=16);p.add_argument('--validation-shards',type=int,default=4);run(p.parse_args())
