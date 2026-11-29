"""Retain native validation teacher inputs and verify the stored repair errors."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,collections,json,os,tempfile
import numpy as np
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import ReleaseWriter,AugmentationStore
from pkabench.sabdab_repair import atomkey,resite,cif_bytes,load_frame
from sabdab_v7_repair_build import ROOT,read,prepare_input,teacher,validate_errors


def native(spec):
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[0]})
    uid=spec['unit_id']
    try:
        store,frame,atoms,md,renumber=prepare_input(uid)
        prov=[dict(chain=k[0],number=k[1],insertion=k[2],provenance='native',added_atoms=[]) for k in dict.fromkeys(atomkey(a)[:3] for a in atoms)]
        top,sites,evidence,real,known=resite(atoms,md,prov)
        with tempfile.TemporaryDirectory(prefix='sab-repair-baseline-') as tmp:labels,mappings,arrays=teacher(top,md,real,Path(tmp))
        arrays['canonical_cif']=np.frombuffer(cif_bytes(atoms),np.uint8)
        return uid,dict(status='complete',labels=labels,sites=sites,request=dict(mappings=mappings),structure=md['structure'],native_prepared_frame_sha256=store.by_id[uid]['sha256']),arrays
    except Exception as e:return uid,dict(status='failed',error=repr(e)),{}


def build():
    require_compute(threads=9)
    specs=read(ROOT/'validation-plan.json')['specs'];root=ROOT/'validation-native-baselines'
    cpus=sorted(os.sched_getaffinity(0));tasks=[]
    # Worker affinity is assigned round-robin by initializer, before native().
    with ReleaseWriter(root,dict(policy='same native validation teacher; retained for independent error replay',release_active=False),zstd_level=1) as writer:
        with ProcessPoolExecutor(8,initializer=initialise,initargs=(cpus[1:],)) as pool:
            for uid,md,arrays in pool.map(native,[s for s in specs if s['unit_id'] not in writer.ids],chunksize=1):
                writer.add(uid,md,arrays,summary=dict(status=md['status']))
        writer.finish(expected_ids=[s['unit_id'] for s in specs])


def initialise(cpus):
    import multiprocessing
    index=(multiprocessing.current_process()._identity[-1]-1)%len(cpus);os.sched_setaffinity(0,{cpus[index]})


def verify():
    require_compute(threads=2)
    from sabdab_v7_repair_finalize import collect,summarize_validation
    validation=collect('validation',4);summarize_validation(validation)
    baseline=AugmentationStore(ROOT/'validation-native-baselines');counts=collections.Counter();mismatches=[];max_difference=0.
    for row in validation.rows:
        uid=row['id'];md=validation.raw(uid)['metadata'];native=baseline.raw(uid)
        if native['metadata']['status']!='complete':mismatches.append(dict(unit_id=uid,error='native baseline teacher failed'));continue
        if md['result']['status']=='failed':counts['repair_failed_no_trusted_labels']+=1;continue
        atoms,_=load_frame(native);nm=native['metadata']
        replay=validate_errors(nm['sites'],nm['labels'],md['sites'],md['labels'],atoms,md['result']['corruption'])
        old=md['result']['validation_errors'];same=len(replay)==len(old)
        if same:
            for a,b in zip(replay,old):
                same &= {k:v for k,v in a.items() if k not in ('abs_dpKa','signed_dpKa')}=={k:v for k,v in b.items() if k not in ('abs_dpKa','signed_dpKa')}
                max_difference=max(max_difference,abs(a['abs_dpKa']-b['abs_dpKa']),abs(a['signed_dpKa']-b['signed_dpKa']))
        if not same or max_difference>.001:mismatches.append(dict(unit_id=uid,error='native baseline/error replay differs beyond 0.001 pKa'))
        elif replay==old:counts['exact_native_teacher_error_replay']+=1
        else:counts['native_teacher_replay_within_0p001_pKa']+=1
    atomic_json(ROOT/'validation-independent-verification.json',dict(status='passed' if not mismatches else 'failed',counts=dict(counts),mismatches=mismatches,max_replay_difference_pKa=max_difference,tolerance_pKa=.001,
        native_baseline_manifest_sha256=digest(ROOT/'validation-native-baselines/manifest.json'),release_active=False))
    if mismatches:raise ValueError('Validation native teacher replay differs')


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('action',choices=['build','verify']);a=p.parse_args()
    (build if a.action=='build' else verify)()
