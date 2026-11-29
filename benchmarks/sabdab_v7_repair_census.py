"""Read-only census of the frozen native SAbDab repair inputs (Slurm only)."""
import collections, json, sys, importlib.metadata
from pathlib import Path
import pyarrow.parquet as pq
from pkabench.runtime import require_compute, atomic_json, digest
from pkatrain.augmentation_store import AugmentationStore
H=Path.home(); R=H/'_runtime/sabdab-v7-repair-v1'; A=H/'_runtime/sabdab-v7-build-audit-v1'
require_compute(threads=2)
sys.path.insert(0,str(H/'_runtime/envs/ibuilder-andd-v1/lib/python3.11/site-packages'))
import openmm, pdbfixer
fixer_versions={p:importlib.metadata.version(p) for p in ['openmm','pdbfixer']}
sys.path.remove(str(H/'_runtime/envs/ibuilder-andd-v1/lib/python3.11/site-packages'))
rows=pq.read_table(A/'sabdab/units.parquet').to_pylist(); store=AugmentationStore(A/'sabdab/prepared')
counts=collections.Counter(); lengths=collections.Counter(); selected=[]; complete=[]; examples={}
for row in rows:
    uid=row['unit_id']
    if uid not in store.by_id:continue
    frame=store.raw(uid); md=frame['metadata']
    if md['evidence'] is None:
        from pkabench.sabdab_repair import load_frame
        from jaxpropka.topology import load_topology
        from pkabench.sabdab_labels import source_evidence
        atoms,_=load_frame(frame)
        md['evidence'],_,_,_=source_evidence({},load_topology(atoms,gap_policy='cap',freeze_disulfides=True),md['structure'],source_cif_bytes=frame['arrays']['source_cif'].tobytes())
    ds=md['evidence']['defects']
    short=[d for d in ds if d['kind'] in ('internal_gap','terminal_gap') and d['length']<=(3 if d['kind']=='internal_gap' else 10)]
    sc=[d for d in ds if d['kind']=='missing_atoms']
    for d in short:lengths[d['kind']+':'+str(d['length'])]+=1
    if short or sc:
        selected.append(dict(unit_id=uid,role=row['operational_role'],n_res=row['n_res'],sidechains=len(sc),short=short))
        counts['repair']+=1;counts['repair_'+row['operational_role']]+=1
        examples.setdefault('short' if short else 'sidechain',md)
    elif not ds:
        complete.append(dict(unit_id=uid,role=row['operational_role'],n_res=row['n_res']))
        examples.setdefault('complete',md)
    counts['prepared']+=1
atomic_json(R/'census.json',dict(counts=dict(counts),short_lengths=dict(lengths),selected=selected,complete=complete,
 versions=dict({p:importlib.metadata.version(p) for p in ['numpy','biotite','pyarrow']},**fixer_versions),
 pins={str(p):digest(p) for p in [A/'sabdab/prepared/manifest.json',A/'sabdab/units.parquet',H/'jax-Ka-sabdab-repair/config/v7-split-authority-v2.json']}))
atomic_json(R/'examples.json',examples)
print(json.dumps(dict(counts=dict(counts),lengths=dict(lengths),complete=len(complete)),indent=2))
