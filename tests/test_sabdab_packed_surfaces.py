import copy
import gzip
import io
import json

import numpy as np
import pytest
from biotite.structure.io import pdbx

from pkabench.runtime import digest
from pkabench.sabdab_units import prepare, load_prepared, surface_inventory
from pkatrain.augmentation_store import ReleaseWriter
from masif_annotation_pilot import export_native
from masif_surface_quality import SURFACE_POLICY
from test_sabdab_units import cif, row


def fixture(tmp_path):
    atoms, top, _, meta = prepare(cif(), row())
    file = pdbx.CIFFile(); pdbx.set_structure(file, atoms)
    text = io.StringIO(); file.write(text); payload = text.getvalue().encode()
    store = tmp_path / 'packed'
    with ReleaseWriter(store, {'test': 'synthetic'}, zstd_level=1) as writer:
        frame = writer.add('sabdab:test', {'structure': meta}, {'canonical_cif': np.frombuffer(payload, np.uint8)})
        writer.finish(expected_ids=['sabdab:test'])
    ref = dict(prepared_format='sabdab-packed-native-v1', prepared_store=str(store),
        prepared_manifest_sha256=digest(store / 'manifest.json'), prepared_frame_sha256=frame['sha256'],
        unit_id='sabdab:test', source='sabdab', n=top.n_residues, component=meta['native_component'],
        native_coordinate_sha256=meta['native_coordinate_sha256'], native_source_split=meta['native_source_split'],
        split=meta['operational_role'])
    entry = tmp_path / 'directory'; entry.mkdir()
    with gzip.open(entry / 'AB.cif.gz', 'wb') as stream: stream.write(payload)
    (entry / 'structure.json').write_text(json.dumps(meta))
    directory = dict(ref, entry=str(entry), cif_sha256=digest(entry / 'AB.cif.gz'),
        structure_sha256=digest(entry / 'structure.json'))
    del directory['prepared_format']
    return ref, directory


def test_packed_native_export_matches_directory_and_keeps_both_antibody_chains(tmp_path):
    ref, directory = fixture(tmp_path)
    top, meta = load_prepared(ref)
    assert top.n_residues == 8 and meta['side_by_chain'] == {'A': 'A', 'B': 'A', 'C': 'B', 'D': 'B'}
    for state, canonical in [('A', [0, 1, 2, 3]), ('B', [4, 5, 6, 7])]:
        item = dict(dataset='sabdab', state=state, canonical_residue_ids=canonical, prepared_unit=ref)
        packed = export_native(tmp_path, item, tmp_path / 'new.pdb', surface_policy=SURFACE_POLICY)
        old = export_native(tmp_path, dict(item, prepared_unit=directory), tmp_path / 'old.pdb', surface_policy=SURFACE_POLICY)
        assert packed['pdb_sha256'] == old['pdb_sha256']
        assert packed['canonical_residue_ids'] == canonical


@pytest.mark.parametrize('field', ['prepared_frame_sha256', 'native_coordinate_sha256', 'native_source_split', 'component'])
def test_packed_source_context_changes_are_rejected(tmp_path, field):
    ref, _ = fixture(tmp_path); ref[field] = 'changed'
    with pytest.raises(ValueError): load_prepared(ref)


def test_surface_inventory_preserves_roles_and_rejects_bad_ids(tmp_path):
    ref, _ = fixture(tmp_path)
    item = dict(id='sabdab/test/A', dataset='sabdab', cid='test', state='A', n=4,
        canonical_residue_ids=[0, 1, 2, 3], prepared_unit=ref, split='train', native_source_split='train')
    data = dict(format='sabdab-native-surface-inventory-v1', surface_units=[item])
    path = tmp_path / 'inventory.json'; path.write_text(json.dumps(data))
    assert surface_inventory(path)[0][0]['canonical_residue_ids'] == [0, 1, 2, 3]
    for defect in ['split', 'id', 'canonical_residue_ids']:
        bad = copy.deepcopy(data)
        bad['surface_units'][0][defect] = {'split': 'val', 'id': 'sabdab/other/A', 'canonical_residue_ids': [0, 0, 1, 2]}[defect]
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError): surface_inventory(path)
