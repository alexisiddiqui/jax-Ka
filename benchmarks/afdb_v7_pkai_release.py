"""Resumable, packed AF-view teacher annotations; no training activation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import afdb_v7_pkai_pilot as pilot
from pkabench.afdb_labels import assembly_chains
from pkabench.runtime import atomic_json,digest,require_compute
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter,encode,finalize_workers

KIND='afdb-view-pkai-annotations-v1'
SOURCES=['pinder','pkpdb','sabdab']
SUCCESS='teacher_predictions_obtained'


def read(path):return json.loads(Path(path).read_text())


def checked_run(root):
    run=read(root/'run.json')
    if not run.get('full_annotation_authorized') or run['training_activated']:
        raise ValueError('Invalid annotation authorization or activation')
    for p,sha in run['input_pins'].items():
        if digest(p)!=sha:raise ValueError('Frozen annotation input changed: '+p)
    return run


def estimate_peak(row):
    return 512*1024**2+6*row['_view_raw_bytes']+200000*row['n_res']


def balanced_shards(rows,max_records=1000):
    """Balance large structures between shards without changing owner identity."""
    bins=[[] for _ in range(math.ceil(len(rows)/max_records))];loads=[0.]*len(bins)
    for row in sorted(rows,key=lambda r:(-r['n_res'],r['unit_id'])):
        eligible=[i for i,b in enumerate(bins) if len(b)<max_records]
        index=min(eligible,key=lambda i:(loads[i],len(bins[i]),i))
        bins[index].append(row);loads[index]+=3+(row['n_res']/300.)**2
    return list(zip(bins,loads))


def prepare(args):
    require_compute(threads=3)
    root=args.root;root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists():raise FileExistsError('Annotation release already prepared')
    if not args.authorized:raise ValueError('Full annotation authorization required')
    completed=read(args.release/'completion.json')
    if completed['status']!='full_releases_verified_inactive':raise ValueError('AF view release is not complete')
    old=read(args.release/'run.json');teacher=read(args.pilot/'inputs.json')['config']
    # The scientific preparation and teachers must exactly match the successful pilot.
    for p,sha in teacher['script_pins'].items():
        relative=Path(p).relative_to(Path('/home/coulson/oc/lina4225/jax-Ka'))
        current=Path(__file__).parents[1]/relative
        if digest(current)!=sha:raise ValueError('Scientific pilot code changed: '+str(relative))
    config={k:teacher[k] for k in ['runtime','audit','native_root','teacher_python','teacher_input_pins',
        'pdb2pqr','pdb2pqr_executable_sha256','teacher_geometry_policy']}
    config['release']=str(args.release)
    pins={str(args.release/'run.json'):digest(args.release/'run.json'),
        str(args.release/'completion.json'):digest(args.release/'completion.json'),
        str(args.pilot/'summary.json'):digest(args.pilot/'summary.json'),
        str(args.pilot/'inputs.json'):digest(args.pilot/'inputs.json'),
        str(args.code_manifest):digest(args.code_manifest)}
    pins.update(config['teacher_input_pins']);pins[config['pdb2pqr']]=config['pdb2pqr_executable_sha256']
    code=read(args.code_manifest)
    for relative,sha in code['files'].items():pins[str(args.code_manifest.parent/relative)]=sha
    wanted={};population={}
    for source in SOURCES:
        path=args.release/'views'/source
        manifest_sha=digest(path/'manifest.json')
        with AugmentationStore(path) as store:
            population[source]=len(store.rows)
            for item in store.rows:
                if item['id'] in wanted:raise ValueError('Duplicate AF view owner')
                wanted[item['id']]=dict(source=source,view_frame_sha256=item['sha256'],
                    view_manifest_sha256=manifest_sha,view_raw_bytes=item['raw_bytes'])
        pins[str(path/'manifest.json')]=digest(path/'manifest.json')
    if population!={s:completed['datasets'][s]['views'] for s in SOURCES}:raise ValueError('AF inventory changed')
    for phase in ['cached','new']:
        catalogue=args.release/'models'/f'{phase}-catalogue.json';pins[str(catalogue)]=digest(catalogue)
        for path,sha in read(catalogue)['manifests'].items():pins[str(Path(path)/'manifest.json')]=sha
    rows=[]
    for shard in old['shards']:
        path=Path(shard['path'])
        if digest(path)!=shard['sha256']:raise ValueError('Native inventory changed')
        pins[str(path)]=shard['sha256']
        for row in pq.read_table(path).to_pylist():
            proof=wanted.get(row['unit_id'])
            if proof is None:continue
            if row['source']!=proof['source']:raise ValueError('AF view source differs')
            row.update(native_control=False,_view_frame_sha256=proof['view_frame_sha256'],
                _view_manifest_sha256=proof['view_manifest_sha256'],_view_raw_bytes=proof['view_raw_bytes'])
            rows.append(row)
    if len(rows)!=len(wanted) or {r['unit_id'] for r in rows}!=set(wanted):raise ValueError('Missing or duplicate native owner')
    # Audit every distinct native pin before queuing any teacher work.
    native_pins={}
    for row in rows:
        for p in row['input_pins']:
            if p['path'] in native_pins and native_pins[p['path']]!=p['sha256']:raise ValueError('Contradictory native input pins')
            native_pins[p['path']]=p['sha256']
    for p,sha in native_pins.items():
        if digest(p)!=sha:raise ValueError('Native input changed: '+p)
    (root/'inventory').mkdir(exist_ok=True);owners=[];shards=[]
    for source in SOURCES:
        for batch,weight in balanced_shards([r for r in rows if r['source']==source]):
            index=len(shards);path=root/'inventory'/f'{index:04d}.parquet'
            pq.write_table(pa.Table.from_pylist(batch),path,compression='zstd')
            shard=dict(index=index,source=source,path=str(path),sha256=digest(path),units=len(batch),weight=weight)
            shards.append(shard)
            for row in batch:
                owners.append(dict(unit_id=row['unit_id'],source=source,operational_role=row['operational_role'],
                    n_res=row['n_res'],native_context_sha256=row['native_context_sha256'],
                    view_frame_sha256=row['_view_frame_sha256'],view_manifest_sha256=row['_view_manifest_sha256'],
                    assemblies=[dict(state=s,chains=chains,residues=sum(c['residues'] for c in row['chains'] if c['chain'] in chains))
                        for s,chains in assembly_chains(row).items()],shard=index))
    loads=[0.,0.]
    for shard in sorted(shards,key=lambda s:(-s['weight'],s['index'])):
        node=min(range(2),key=lambda i:(loads[i],i));shard['node']=node;loads[node]+=shard['weight']
    path=root/'owners.parquet';pq.write_table(pa.Table.from_pylist(owners),path,compression='zstd');pins[str(path)]=digest(path)
    run=dict(kind=KIND,full_annotation_authorized=True,training_activated=False,training_qualified=False,
        release_active=False,all_compute_on_coulson=True,cpus_only=True,workers_per_node=64,nodes=['comp0651','comp0652'],
        units=len(rows),population=population,membership_sha256=old['membership_sha256'],config=config,
        input_pins=pins,shards=shards,code_manifest=str(args.code_manifest),
        native_distinct_pins=len(native_pins),native_pin_map_sha256=hashlib.sha256(json.dumps(native_pins,sort_keys=True).encode()).hexdigest(),
        training_qualification_pending=['alternate gap/component environment masks','prepared sidechain quality and terminus audit','training-loader label wiring'])
    atomic_json(root/'run.json',run)
    checked_run(root)
    atomic_json(root/'status.json',dict(status='prepared',units=len(rows),population=population,shards=len(shards),training_qualified=False))
    print(json.dumps(read(root/'status.json'),indent=2),flush=True)


def initialise(config,cpus):
    pilot.init(config,cpus)


def one(row):
    # Renumbered teacher PDBs reserve >=9000 for declared terminal sites.
    capacity=any(sum(c['residues'] for c in row['chains'] if c['chain'] in chains)>=9000
        for chains in assembly_chains(row).values())
    if capacity:
        result=dict(unit_id=row['unit_id'],source=row['source'],n_res=row['n_res'],operational_role=row['operational_role'],
            status='withheld_format_capacity',error='Biological assembly exceeds teacher PDB residue-number capacity',wall_s=0.,
            training_qualified=False,training_activated=False)
        metadata={};arrays={}
    else:
        result,metadata,arrays=pilot.one(row)
        if result['status']!=SUCCESS:result['status']='withheld_teacher_failure'
    metadata.update(result=result,annotation_kind=KIND,annotation_run_sha256=row['_annotation_run_sha256'],
        operational_role=row['operational_role'],native_context_sha256=row['native_context_sha256'],
        view_frame_sha256=row['_view_frame_sha256'],view_manifest_sha256=row['_view_manifest_sha256'],
        training_qualified=False,training_activated=False)
    frame,raw_bytes=encode(dict(metadata,parent=row['unit_id']),arrays,zstd_level=1)
    return result,frame,raw_bytes


def saved_results(path,records):
    from pkatrain.augmentation_store import decode
    result=[]
    for item in records:
        with (path/item['shard']).open('rb') as f:
            f.seek(item['offset']);data=f.read(item['bytes'])
        result.append(decode(data,max_output_size=item['raw_bytes'])['metadata']['result'])
    return result


def build(args):
    require_compute(threads=args.workers+1);run=checked_run(args.root)
    if args.workers!=run['workers_per_node']:raise ValueError('Worker allocation differs from frozen run')
    if os.environ['SLURMD_NODENAME'].split('.')[0]!=run['nodes'][args.node]:raise ValueError('Unexpected compute node')
    run_sha=digest(args.root/'run.json');config=dict(run['config'])
    scratch=Path(tempfile.mkdtemp(prefix='af-pkai-full-',dir=os.environ.get('SLURM_TMPDIR','/tmp')))
    config['scratch']=str(scratch);cpus=sorted(os.sched_getaffinity(0))[1:]
    memory_budget=int((args.workers+1)*2048*1024**2*.7)
    shards=sorted([s for s in run['shards'] if s['node']==args.node],key=lambda s:(-s['weight'],s['index']))
    try:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=initialise,initargs=(config,cpus)) as pool:
            for shard in shards:
                path=Path(shard['path'])
                if digest(path)!=shard['sha256']:raise ValueError('Annotation inventory shard changed')
                rows=pq.read_table(path).to_pylist()
                output=args.root/'annotations'/shard['source']/'workers'/f"{shard['index']:04d}"
                provenance=dict(kind=KIND,annotation_run_sha256=run_sha,inventory_sha256=shard['sha256'],
                    training_qualified=False,release_active=False)
                if (output/'manifest.json').exists():
                    with AugmentationStore(output) as store:
                        if store.manifest['provenance']!=provenance or set(store.by_id)!={r['unit_id'] for r in rows}:
                            raise ValueError('Published annotation shard differs from frozen inventory')
                    print('already complete',shard['index'],flush=True);continue
                started=time.monotonic()
                with ReleaseWriter(output,provenance,zstd_level=1) as writer:
                    results=saved_results(output,writer.rows)
                    queue=[]
                    for row in rows:
                        if row['unit_id'] in writer.ids:continue
                        row['_annotation_run_sha256']=run_sha;queue.append(row)
                    queue.sort(key=lambda r:(-r['n_res'],r['unit_id']))
                    pending={};reserved=0;last=0.
                    while queue or pending:
                        while queue and len(pending)<args.workers:
                            candidate=next((i for i,r in enumerate(queue) if not pending or reserved+estimate_peak(r)<=memory_budget),None)
                            if candidate is None:break
                            row=queue.pop(candidate);cost=estimate_peak(row)
                            future=pool.submit(one,row);pending[future]=cost;reserved+=cost
                        done,_=wait(pending,return_when=FIRST_COMPLETED)
                        for future in done:
                            reserved-=pending.pop(future);result,frame,raw_bytes=future.result();results.append(result)
                            writer.add_encoded(result['unit_id'],frame,raw_bytes,
                                summary=dict(source=result['source'],status=result['status'],n_res=result['n_res']))
                        if time.monotonic()-last>=15 or not queue and not pending:
                            writer.checkpoint();last=time.monotonic()
                            atomic_json(output/'progress.json',dict(done=len(results),expected=len(rows),node=args.node,
                                shard=shard['index'],source=shard['source'],statuses=dict(Counter(r['status'] for r in results)),
                                elapsed_s=time.monotonic()-started,active=len(pending)))
                    writer.finish(expected_ids=[r['unit_id'] for r in rows])
                pq.write_table(pilot.outcomes_table(results),output/'outcomes.parquet',compression='zstd')
                atomic_json(output/'complete.json',dict(units=len(results),statuses=dict(Counter(r['status'] for r in results)),
                    manifest_sha256=digest(output/'manifest.json'),elapsed_s=time.monotonic()-started))
                print('completed shard',shard['index'],len(results),Counter(r['status'] for r in results),flush=True)
        atomic_json(args.root/f'node-{args.node}-complete.json',dict(status='node_shards_complete',
            annotation_run_sha256=run_sha,node=args.node,shards=[s['index'] for s in shards]))
    finally:shutil.rmtree(scratch,ignore_errors=True)


def verify_annotation(record,index,owner,run_sha,teacher_pins=None):
    meta=record['metadata'];result=meta['result'];uid=owner['unit_id']
    if (meta['parent']!=uid or result['unit_id']!=uid or index['id']!=uid
        or meta['annotation_run_sha256']!=run_sha or meta['annotation_kind']!=KIND):raise ValueError('Annotation ownership changed')
    for key in ['native_context_sha256','view_frame_sha256','view_manifest_sha256','operational_role']:
        if meta[key]!=owner[key]:raise ValueError('Annotation context changed: '+key)
    if result['source']!=owner['source'] or result['n_res']!=owner['n_res']:raise ValueError('Source or scope changed')
    if any(d[k] for d in [meta,result] for k in ['training_qualified','training_activated']):
        raise ValueError('Unapproved training qualification')
    if result['status']!=SUCCESS:
        if result['status'] not in {'withheld_teacher_failure','withheld_format_capacity'} or not result.get('error'):
            raise ValueError('Unexplained missing teacher')
        if 'alternate' in meta:raise ValueError('Withheld record contains an unqualified partial teacher')
        return
    alt=meta['alternate'];states={a['state'] for a in owner['assemblies']}
    pilot.validate(alt['labels'],states)
    if teacher_pins is not None and alt['request']['teacher_input_pins']!=teacher_pins:
        raise ValueError('Teacher package or model pins differ from frozen run')
    if set(alt['request']['states'])!=states or set(alt['request']['mappings'])!=states:raise ValueError('Teacher assembly states changed')
    for assembly in owner['assemblies']:
        state=assembly['state'];mapping=alt['request']['mappings'][state]
        residues=[tuple(r[2:]) for r in mapping['residues']]
        if (len(residues)!=assembly['residues'] or len(set(residues))!=len(residues)
            or {r[0] for r in residues}!=set(assembly['chains'])):raise ValueError('Teacher split a biological assembly or changed residue scope')
        data=record['arrays']['alternate_teacher_pdb_'+state].tobytes()
        if hashlib.sha256(data).hexdigest()!=alt['preparation'][state]['teacher_pdb_sha256']:
            raise ValueError('Prepared teacher atoms changed')
        known=set(residues);expected=None
        for method in ['pkai','pkai_plus']:
            keys={tuple(r[:4]) for r in alt['labels'][method][state]}
            if any(k[:3] not in known for k in keys):raise ValueError('Teacher labels an unknown residue')
            if expected is not None and keys!=expected:raise ValueError('Teacher models differ in labelled site identity')
            expected=keys


def finalize(args):
    require_compute(threads=1);run=checked_run(args.root);run_sha=digest(args.root/'run.json')
    owners=pq.read_table(args.root/'owners.parquet').to_pylist();by_id={r['unit_id']:r for r in owners}
    results=[];summaries={}
    for source in SOURCES:
        expected=sorted(r['unit_id'] for r in owners if r['source']==source)
        workers=[args.root/'annotations'/source/'workers'/f"{s['index']:04d}" for s in run['shards'] if s['source']==source]
        path=args.root/'annotations'/source
        if not (path/'manifest.json').exists():
            finalize_workers(path,workers,dict(kind=KIND,source=source,annotation_run_sha256=run_sha,
                training_qualified=False,release_active=False),expected_ids=expected,file_limit=2000,
                check_record=lambda record,item:verify_annotation(record,item,by_id[item['id']],run_sha,run['config']['teacher_input_pins']))
        with AugmentationStore(path) as store:
            store.verify_files()
            if set(store.by_id)!=set(expected):raise ValueError('Final annotation inventory changed')
            for uid in expected:
                record=store.raw(uid);verify_annotation(record,store.by_id[uid],by_id[uid],run_sha,run['config']['teacher_input_pins'])
                results.append(record['metadata']['result'])
            summaries[source]=dict(units=len(expected),manifest_sha256=digest(path/'manifest.json'),
                compressed_bytes=store.manifest['compressed_bytes'])
    pq.write_table(pilot.outcomes_table(results),args.root/'outcomes.parquet',compression='zstd')
    counts=Counter(r['status'] for r in results)
    for source in SOURCES:
        group=[r for r in results if r['source']==source]
        summaries[source].update(statuses=dict(Counter(r['status'] for r in group)),
            sites={m:sum(r.get('sites',{}).get(m,0) for r in group) for m in ['pkai','pkai_plus']})
    withheld=[r for r in results if r['status']!=SUCCESS]
    pq.write_table(pilot.outcomes_table(withheld) if withheld else pa.table({'unit_id':pa.array([],pa.string())}),
        args.root/'withheld.parquet',compression='zstd')
    receipt=dict(status='annotations_verified_inactive',units=len(results),population=run['population'],datasets=summaries,
        statuses=dict(counts),withheld=len(withheld),annotation_run_sha256=run_sha,
        training_qualified=False,training_activated=False,release_active=False,
        training_qualification_pending=run['training_qualification_pending'])
    atomic_json(args.root/'completion.json',receipt);atomic_json(args.root/'status.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--root',type=Path,required=True)
    prep.add_argument('--release',type=Path,required=True);prep.add_argument('--pilot',type=Path,required=True)
    prep.add_argument('--code-manifest',type=Path,required=True);prep.add_argument('--authorized',action='store_true')
    work=sub.add_parser('build');work.add_argument('--root',type=Path,required=True)
    work.add_argument('--node',type=int,choices=[0,1],required=True);work.add_argument('--workers',type=int,default=64)
    final=sub.add_parser('finalize');final.add_argument('--root',type=Path,required=True)
    args=p.parse_args();{'prepare':prepare,'build':build,'finalize':finalize}[args.command](args)


if __name__=='__main__':main()
