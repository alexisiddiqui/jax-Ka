"""Measure errors on QC-rejected validation structures, without admitting labels.

The frozen repair runs unchanged. Its final heavy coordinates are captured when
physical QC rejects them; diagnostic pKAI outputs can never enter the pool.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,os,tempfile,traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter
import pkabench.sabdab_repair as core
from sabdab_v7_repair_build import ROOT,read,prepare_input,synthetic,teacher,validate_errors
from sabdab_v7_native_scope import atom_signature
from sabdab_v7_repair_precision import repair as repair_pipeline


def initialise(cpus):
    import multiprocessing
    i=(multiprocessing.current_process()._identity[-1]-1)%len(cpus);os.sched_setaffinity(0,set(cpus[i]))


def one(spec):
    uid=spec['unit_id'];result=dict(status='failed',unit_id=uid,diagnostic_only=True,training_usable=False,release_active=False)
    try:
        source,frame,original,md,renumber=prepare_input(uid);atoms,md,corruption=synthetic(original,md,spec)
        capture=[];as_atoms=core._as_atoms
        def remember(top,pos):
            a=as_atoms(top,pos);capture.append(a);return a
        core._as_atoms=remember
        try:
            repaired,qc,prov=repair_pipeline(atoms,md,seed=17)
            result['qc_replay_passed_original_still_excluded']=True
        except core.RepairFailure as exc:
            qc=exc.qc
        finally:core._as_atoms=as_atoms
        if len(capture)<2:raise ValueError('No final relaxed coordinate capture')
        initial=capture[-2];relaxed=capture[-1];original_keys={core.atomkey(a) for a in atoms};initial_keys={core.atomkey(a) for a in initial}
        seqs={s['chain']:s['sequence'] for s in md['evidence']['sequences']}
        keep=[]
        for a in relaxed:
            k=core.atomkey(a);keep.append(str(a.element)!='H' and k in initial_keys and (k[3]!='OXT' or k in original_keys or k[1]==len(seqs[k[0]])))
        repaired=relaxed[np.asarray(keep)];native_res={k[:3] for k in original_keys};prov=[]
        for k in dict.fromkeys(core.atomkey(a)[:3] for a in repaired):
            added=[core.atomkey(a)[3] for a in repaired if core.atomkey(a)[:3]==k and core.atomkey(a) not in original_keys]
            flag='modelled_residue' if k not in native_res else 'rebuilt_sidechain' if added else 'native'
            prov.append(dict(chain=k[0],number=k[1],insertion=k[2],provenance=flag,added_atoms=added))
        topology,sites,evidence,real,known=core.resite(repaired,md,prov)
        with tempfile.TemporaryDirectory(prefix='sab-repair-rejected-diagnostic-') as tmp:labels,mappings,arrays=teacher(topology,md,real,Path(tmp))
        native=AugmentationStore(ROOT/'validation-native-baselines').raw(uid)['metadata']
        errors=validate_errors(native['sites'],native['labels'],sites,labels,original,corruption)
        arrays['canonical_cif']=np.frombuffer(core.cif_bytes(repaired),np.uint8)
        result.update(status='diagnostic_labels_only_QC_rejected',qc=qc,corruption=corruption,validation_errors=errors,
            label_structure_sha256=atom_signature(repaired))
        metadata=dict(result=result,sites=sites,labels=labels,structure=md['structure'],residue_provenance=prov,
            request=dict(mappings=mappings),label_structure_sha256=atom_signature(repaired))
        return uid,metadata,arrays
    except Exception as exc:
        result.update(error=repr(exc),traceback=traceback.format_exc()[-4000:]);return uid,dict(result=result),{}


def summarize(store):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows=[];statuses=collections.Counter();failures=[]
    for row in store.rows:
        result=store.raw(row['id'])['metadata']['result'];statuses[result['status']]+=1
        if result['status']=='failed':failures.append(result);continue
        rows.extend(dict(unit_id=row['id'],**r) for r in result['validation_errors'])
    if rows:pq.write_table(pa.Table.from_pylist(rows),ROOT/'validation-rejected-errors.parquet',compression='zstd')
    groups=collections.defaultdict(list)
    for r in rows:
        for subset in ['all']+(['interface'] if r['interface'] else []):groups[r['model'],r['state'],r['group'],r['category'],subset].append(r['abs_dpKa'])
    table=[]
    for key,values in sorted(groups.items()):
        model,state,group,category,subset=key
        table.append(dict(model=model,state=state,group=group,category=category,subset=subset,n=len(values),median=float(np.median(values)),p95=float(np.quantile(values,.95)),maximum=float(max(values))))
    atomic_json(ROOT/'validation-rejected-summary.json',dict(attempted=len(store.rows),statuses=dict(statuses),failures=failures,table=table,
        diagnostic_only=True,training_usable=False,core_source_sha256=digest(Path(core.__file__))))


def run():
    require_compute(threads=17)
    validation=AugmentationStore(ROOT/'validation-packed');failed={r['id'] for r in validation.rows if r['summary']['status']=='failed'}
    specs=[s for s in read(ROOT/'validation-plan.json')['specs'] if s['unit_id'] in failed]
    root=ROOT/'validation-rejected-diagnostics';cached=ROOT/'validation-rejected-base-diagnostics'
    if root.exists() and (root/'manifest.json').exists() and not cached.exists():root.rename(cached)
    previous=AugmentationStore(cached) if cached.exists() else None
    cpus=sorted(os.sched_getaffinity(0));groups=[cpus[1+2*i:3+2*i] for i in range(8)]
    provenance=dict(diagnostic_only=True,training_usable=False,release_active=False,frozen_core_sha256=digest(Path(core.__file__)),
        precision_policy_sha256=digest(Path(__file__).with_name('sabdab_v7_repair_precision.py')),
        cached_manifest_sha256=digest(cached/'manifest.json') if previous else None)
    with ReleaseWriter(root,provenance,zstd_level=1) as writer:
        if previous:
            for row in previous.rows:
                if row['id'] in failed and row['id'] not in writer.ids and row['summary']['status']=='diagnostic_labels_only_QC_rejected':
                    frame=previous.raw(row['id']);writer.add(row['id'],frame['metadata'],frame['arrays'],summary=row['summary'])
        with ProcessPoolExecutor(8,initializer=initialise,initargs=(groups,)) as pool:
            for uid,md,arrays in pool.map(one,[s for s in specs if s['unit_id'] not in writer.ids],chunksize=1):
                writer.add(uid,md,arrays,summary=dict(status=md['result']['status']))
        writer.finish(expected_ids=[s['unit_id'] for s in specs])
    if previous:previous.close()
    with AugmentationStore(root) as store:summarize(store)


if __name__=='__main__':run()
