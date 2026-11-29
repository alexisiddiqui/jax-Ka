"""Pinned repaired SAbDab native inputs for AF geometry and teacher replay."""
import copy
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from pkabench.runtime import digest
from .augmentation_store import AugmentationStore
from .production_graphs import ProductionStore,arrays_digest,FIELDS


def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=8)
def frames(path):return AugmentationStore(path)


@lru_cache(maxsize=4)
def graph_inputs(path,expected_sha):
    path=Path(path)
    if digest(path)!=expected_sha:raise ValueError('Repaired native graph manifest changed')
    manifest=json.loads(path.read_text());store=ProductionStore(manifest['store'])
    records={r['id']:r for r in manifest['records']}
    packed={r['id']:r for r in json.loads((store.path/'records.json').read_text())}
    return store,records,packed


def repaired_frame(row):
    proof=row['native_repair'];uid=row['unit_id'];store=frames(proof['store'])
    indexed=store.by_id[uid]
    if indexed['sha256']!=proof['frame_sha256'] or indexed['summary']['repair_tier']!=proof['tier']:
        raise ValueError('Selected repaired frame or tier changed')
    frame=store.raw(uid)
    if proof['tier']!='native':return frame
    # Native fallback teachers were copied byte-for-byte. Their coordinates
    # remain in a separately pinned original prepared record.
    native=frames(proof['native_prepared_store'])
    if native.by_id[uid]['sha256']!=proof['native_prepared_frame_sha256']:
        raise ValueError('Native fallback prepared frame changed')
    prepared=native.raw(uid);md=dict(prepared['metadata'],**frame['metadata'])
    md['structure']=prepared['metadata']['structure'];md['result']=indexed['summary']
    md.setdefault('true_termini',prepared['metadata']['result']['true_termini'])
    md.setdefault('known_termini',prepared['metadata']['result']['known_termini'])
    md['label_structure_sha256']=md['structure']['native_coordinate_sha256']
    return dict(metadata=md,arrays=dict(prepared['arrays'],**frame['arrays']))


def load_repaired(row):
    from biotite.structure.io import pdbx
    if row['source']!='sabdab':raise ValueError('Repaired adapter requires SAbDab ownership')
    frame=repaired_frame(row);md=frame['metadata'];meta=md['structure'];proof=row['native_repair']
    expected_role={'train':'train','test':'validation'}[meta['native_source_split']]
    if row['operational_role']!=expected_role:raise ValueError('Published SAbDab role changed')
    if meta['native_coordinate_sha256']!=row['native_context_sha256']:
        raise ValueError('Repaired native coordinate receipt differs')
    atoms=pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(frame['arrays']['canonical_cif'].tobytes().decode())),
        model=1,altloc='occupancy',use_author_fields=True,include_bonds=True)
    store,records,packed=graph_inputs(proof['graph_manifest'],proof['graph_manifest_sha256'])
    record=records[row['id']]
    if fingerprint(record)!=proof['graph_record_sha256']:raise ValueError('Repaired graph owner or query policy changed')
    if record['native_coordinate_sha256']!=row['native_context_sha256']:raise ValueError('Graph and repaired coordinates differ')
    graph=store.raw(row['id'])
    if arrays_digest(graph,FIELDS['pinder'])!=packed[row['id']]['arrays_sha256']:
        raise ValueError('Repaired native graph arrays changed')
    mask_name='train_mask' if row['operational_role']=='train' else 'eval_mask'
    sites=[s for s in md['sites'] if s[mask_name]]
    flags=np.asarray(record['query_functional_atoms_rebuilt'],bool)|np.asarray(record['query_modelled_residue'],bool)
    if len(sites)!=len(graph['query_residue']) or flags.shape!=(len(sites),):raise ValueError('Repaired native query count differs')
    if proof['tier']!='native':
        actual=np.asarray([s['functional_atoms_rebuilt'] or s['modelled_residue'] for s in sites],bool)
        if not np.array_equal(flags,actual):raise ValueError('Repaired query exclusion policy differs')
    return atoms,graph,meta,dict(true_termini=copy.deepcopy(md['true_termini']),
        native_query_sites=sites,native_default_query_mask=~flags,
        native_repair_tier=proof['tier'],native_frame_sha256=proof['frame_sha256'],
        native_query_policy_sha256=fingerprint(dict(exclude_rebuilt_site_labels=True,
            functional_atoms_rebuilt=record['query_functional_atoms_rebuilt'],modelled_residue=record['query_modelled_residue'])))
