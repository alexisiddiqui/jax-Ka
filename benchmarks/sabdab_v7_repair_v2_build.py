"""Fixed v2 gap rescue and side-chain fallback. Never alters v1 artifacts."""
from __future__ import annotations
import argparse,collections,copy,functools,json,os,subprocess,sys,tempfile,traceback
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,digest,require_compute
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter,decode
import pkabench.sabdab_repair_v2 as core
import sabdab_v7_repair_build as driver
from sabdab_v7_repair_build import read,H,AUDIT
V1=H/'_runtime/sabdab-v7-repair-v1'
ROOT=H/'_runtime/sabdab-v7-repair-v2'
LIMIT_A=.0001


def precision_repair(atoms,md,*,seed=17,sidechain_only=False):
    original_function=core._as_atoms;captured=[];maximum=None
    def watch(top,pos):
        a=original_function(top,pos);captured.append(a);return a
    core._as_atoms=watch
    try:
        return core.repair(atoms,md,seed=seed,sidechain_only=sidechain_only)
    except ValueError as exc:
        if str(exc)!='PDBFixer changed observed identity/coordinate' or not captured:raise
        old={core.atomkey(a):a for a in atoms};new={core.atomkey(a):a for a in captured[0]}
        if not old.keys()<=new.keys() or any(str(new[k].res_name)!=str(a.res_name) for k,a in old.items()):raise
        maximum=max(float(np.max(np.abs(new[k].coord-a.coord))) for k,a in old.items())
        if maximum>LIMIT_A:raise
    finally:core._as_atoms=original_function
    count=0
    def restore(top,pos):
        nonlocal count
        a=original_function(top,pos);count+=1
        if count==1:
            old={core.atomkey(x):x.coord for x in atoms}
            for i,x in enumerate(a):
                if core.atomkey(x) in old:a.coord[i]=old[core.atomkey(x)]
        return a
    core._as_atoms=restore
    try:
        a,qc,provenance=core.repair(atoms,md,seed=seed,sidechain_only=sidechain_only)
        qc['input_precision_roundtrip_restored_A']=maximum;return a,qc,provenance
    except core.RepairFailure as exc:
        exc.qc['input_precision_roundtrip_restored_A']=maximum;raise
    finally:core._as_atoms=original_function


def attempt(spec,dest,validation,tier):
    driver.repair=functools.partial(precision_repair,sidechain_only=tier=='sidechain_only')
    driver.resite=functools.partial(core.resite,preserve_short_gaps=tier=='sidechain_only')
    if validation:
        # Cached native baseline teacher is identical to v1; never rerun it.
        baseline=AugmentationStore(V1/'validation-native-baselines').raw(spec['unit_id'])
        original_teacher=driver.teacher;first=[True]
        def cached_teacher(top,md,real,directory):
            if first[0]:
                first[0]=False
                return baseline['metadata']['labels'],baseline['metadata']['request']['mappings'],{k:v for k,v in baseline['arrays'].items() if k.startswith('teacher_pdb_')}
            return original_teacher(top,md,real,directory)
        driver.teacher=cached_teacher
    driver.one(spec,dest,validation)
    if validation:driver.teacher=original_teacher
    info=read(str(dest)+'.json');result=info['result'];result['repair_tier']=tier
    if dest.exists():
        f=decode(dest.read_bytes(),max_output_size=info['raw_bytes']);f['metadata']['result']=result
        return result,f
    return result,None


def one(spec,dest,validation=False):
    uid=spec['unit_id'];old=AugmentationStore(V1/('validation-packed' if validation else 'build-packed')).by_id[uid]['summary']
    native=AugmentationStore(H/'_runtime/sabdab-v7-pkai-build-v1/full/labels') if not validation else None
    native_qualified=bool(native and uid in native.by_id and native.by_id[uid]['summary']['status']=='qualified')
    attempts=[];winner=None
    tiers=['full'] if validation else (['full','sidechain_only'] if 'Filled-gap peptide geometry failed' in old.get('error','') else ['sidechain_only'])
    for tier in tiers:
        result,f=attempt(spec,dest,validation,tier)
        eligible=f is not None and (validation or not native_qualified or result['status']=='qualified')
        attempts.append(dict(tier=tier,eligible=eligible,**result))
        if eligible:winner=f;break
        dest.unlink(missing_ok=True)
    if winner is None:
        result=dict(unit_id=uid,status='failed' if validation else 'native_fallback',repair_tier='native',attempts=attempts,release_active=False)
        atomic_json(str(dest)+'.json',dict(result=result));return
    result=winner['metadata']['result'];result['repair_attempts']=attempts
    from pkatrain.augmentation_store import encode
    blob,raw=encode(winner['metadata'],winner['arrays'],zstd_level=1);dest.write_bytes(blob)
    atomic_json(str(dest)+'.json',dict(result=result,raw_bytes=raw))


def run(args):
    require_compute(threads=args.workers*2+1)
    assert (ROOT/'gap-failure-census.json').exists(),'Census must precede rescue'
    from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
    source=AugmentationStore(V1/('validation-packed' if args.validation else 'build-packed'))
    native=AugmentationStore(H/'_runtime/sabdab-v7-pkai-build-v1/full/labels')
    plan={s['unit_id']:s for s in read(V1/'validation-plan.json')['specs']}
    tasks=[]
    for row in source.rows:
        uid=row['id'];old=row['summary']
        regression=uid in native.by_id and native.by_id[uid]['summary']['status']=='qualified' and old['status']!='qualified'
        if old['status']=='failed' or (not args.validation and regression):tasks.append(plan[uid] if args.validation else dict(unit_id=uid))
    tasks=sorted(tasks,key=lambda s:s['unit_id'])[args.shard::args.shards]
    out=ROOT/('validation-rescue' if args.validation else 'tier-attempts')/f'{args.shard:03d}'
    pins=dict(protocol_sha256=digest(ROOT/'rescue-protocol.md'),validation=args.validation,shard=args.shard,shards=args.shards,
        selection=tasks,source_sha256=digest(__file__),core_sha256=digest(Path(core.__file__)),release_active=False)
    cpus=sorted(os.sched_getaffinity(0))
    def worker(spec,index,tmp):
        dest=Path(tmp)/(str(index)+'.bin');dest.unlink(missing_ok=True);Path(str(dest)+'.json').unlink(missing_ok=True)
        cmd=['taskset','-c',','.join(str(c) for c in cpus[1+2*index:3+2*index]),sys.executable,__file__,'--one',json.dumps(spec),'--destination',str(dest)]
        if args.validation:cmd+=['--validation']
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=3600)
        if not Path(str(dest)+'.json').exists():raise RuntimeError(str((p.returncode,p.stdout[-2000:],p.stderr[-3000:])))
        return read(str(dest)+'.json'),dest
    with ReleaseWriter(out,pins,zstd_level=1) as writer,tempfile.TemporaryDirectory(prefix='repair-v2-') as tmp,ThreadPoolExecutor(args.workers) as pool:
        todo=iter([s for s in tasks if s['unit_id'] not in writer.ids]);pending={}
        for i in range(args.workers):
            spec=next(todo,None)
            if spec:pending[pool.submit(worker,spec,i,tmp)]=i
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                index=pending.pop(future);info,dest=future.result();res=info['result'];uid=res['unit_id']
                if dest.exists():
                    f=decode(dest.read_bytes(),max_output_size=info['raw_bytes']);writer.add(uid,f['metadata'],f['arrays'],summary={k:v for k,v in res.items() if k!='validation_errors'})
                else:writer.add(uid,dict(result=res),{},summary=res)
                atomic_json(out/'progress.json',dict(done=len(writer.ids),total=len(tasks),tiers=dict(collections.Counter(r['summary']['repair_tier'] for r in writer.rows))))
                print(json.dumps(dict(id=uid,tier=res['repair_tier'],status=res['status'])),flush=True)
                spec=next(todo,None)
                if spec:pending[pool.submit(worker,spec,index,tmp)]=index
        writer.finish(expected_ids=[s['unit_id'] for s in tasks])

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--one');p.add_argument('--destination',type=Path);p.add_argument('--validation',action='store_true')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=16);p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    if a.one:one(json.loads(a.one),a.destination,a.validation)
    else:run(a)
