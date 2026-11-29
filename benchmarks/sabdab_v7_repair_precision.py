"""Conditional input precision restoration; no physical repair/QC rule changes.

The frozen repair is returned unchanged whenever it succeeds or fails physical
QC. Only an identity-preserving PDBFixer coordinate round-trip failure <=1e-4 A
is retried, restoring the deposited heavy coordinates before Amber relaxation.
"""
from __future__ import annotations
import argparse,json,os,tempfile,traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter,decode
import pkabench.sabdab_repair as core
import sabdab_v7_repair_build as driver
from sabdab_v7_repair_build import ROOT,AUDIT,H,read

LIMIT_A=.0001


def repair(atoms,md,*,seed=17):
    original_function=core._as_atoms;captured=[];maximum=None
    def watch(top,pos):
        a=original_function(top,pos);captured.append(a);return a
    core._as_atoms=watch
    try:
        return core.repair(atoms,md,seed=seed)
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
        a,qc,provenance=core.repair(atoms,md,seed=seed)
        qc['input_precision_roundtrip_restored_A']=maximum;return a,qc,provenance
    except core.RepairFailure as exc:
        exc.qc['input_precision_roundtrip_restored_A']=maximum;raise
    finally:core._as_atoms=original_function


def initialise(cpus):
    import multiprocessing
    i=(multiprocessing.current_process()._identity[-1]-1)%len(cpus);os.sched_setaffinity(0,set(cpus[i]))


def retry_one(task):
    spec,validation,old_error=task;uid=spec['unit_id'];driver.repair=repair
    with tempfile.TemporaryDirectory(prefix='sab-repair-precision-') as tmp:
        dest=Path(tmp)/'record.bin';driver.one(spec,dest,validation)
        result=read(str(dest)+'.json')['result'];result['precision_original_failure']=old_error;result['conditional_precision_retry']=True
        if dest.exists():
            info=read(str(dest)+'.json');frame=decode(dest.read_bytes(),max_output_size=info['raw_bytes']);frame['metadata']['result']=result
            return uid,frame['metadata'],frame['arrays']
        return uid,dict(result=result),{}


def merge(base_path,retry_path,target):
    base=AugmentationStore(base_path);retry=AugmentationStore(retry_path)
    provenance=dict(policy='sabdab-v7-repair-v1 with conditional input precision restoration',release_active=False,
        base_manifest_sha256=digest(Path(base_path)/'manifest.json'),retry_manifest_sha256=digest(Path(retry_path)/'manifest.json'),
        precision_source_sha256=digest(__file__),input_roundtrip_limit_A=LIMIT_A)
    with ReleaseWriter(target,provenance,zstd_level=1) as writer:
        for row in base.rows:
            uid=row['id']
            if uid in writer.ids:continue
            source=retry if uid in retry.by_id else base;frame=source.raw(uid);result=frame['metadata']['result']
            writer.add(uid,frame['metadata'],frame['arrays'],summary={k:v for k,v in result.items() if k!='validation_errors'})
        writer.finish(expected_ids=base.by_id)
    base.close();retry.close()


def run(kind):
    require_compute(threads=17)
    validation=kind=='validation'
    from sabdab_v7_repair_finalize import collect
    if validation:
        base=ROOT/'validation-base-packed'
        if not base.exists():(ROOT/'validation-packed').rename(base)
    else:
        s=collect('build',16,target_name='build-base-packed');s.close();base=ROOT/'build-base-packed'
    source=AugmentationStore(base);plan={s['unit_id']:s for s in read(ROOT/'validation-plan.json')['specs']} if validation else None
    tasks=[]
    for row in source.rows:
        result=row['summary']
        if result['status']=='failed' and 'PDBFixer changed observed identity/coordinate' in result.get('error',''):
            spec=plan[row['id']] if validation else dict(unit_id=row['id']);tasks.append((spec,validation,result['error']))
    out=ROOT/(kind+'-precision-retries');cpus=sorted(os.sched_getaffinity(0));groups=[cpus[1+2*i:3+2*i] for i in range(8)]
    provenance=dict(conditional_precision_retry=True,limit_A=LIMIT_A,base_manifest_sha256=digest(base/'manifest.json'),source_sha256=digest(__file__),release_active=False)
    with ReleaseWriter(out,provenance,zstd_level=1) as writer:
        with ProcessPoolExecutor(8,initializer=initialise,initargs=(groups,)) as pool:
            for uid,md,arrays in pool.map(retry_one,[t for t in tasks if t[0]['unit_id'] not in writer.ids],chunksize=1):
                writer.add(uid,md,arrays,summary={k:v for k,v in md['result'].items() if k!='validation_errors'})
        writer.finish(expected_ids=[t[0]['unit_id'] for t in tasks])
    source.close();merge(base,out,ROOT/(kind+'-packed'))
    atomic_json(ROOT/(kind+'-precision-summary.json'),dict(attempted=len(tasks),results=[r['summary'] for r in AugmentationStore(out).rows],release_active=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('kind',choices=['build','validation']);a=p.parse_args();run(a.kind)
