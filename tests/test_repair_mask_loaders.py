"""Exercise repaired-site supervision through the actual paired batch loaders."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from pkatrain import gqt_paired_pinder as gp, production_loading as pl, production_v7 as v7
from pkatrain.loading import BucketPolicy, LoaderConfig
from pkatrain.production_graphs import FIELDS


@pytest.fixture
def inventory(monkeypatch, tmp_path):
    policy = BucketPolicy((4,), (3,))
    capacity = [4, 2, 4, 4, 2]
    manifests = {}
    raw = {}
    for source in ('pinder', 'sabdab'):
        row = dict(id='record', source=source, source_native_id=source+'-native',
                   split='train', min_fraction=.5, n=3, k=2, q=3, s=3, sk=2,
                   w_burial_mean=1., w_interface_mean=1.,
                   query_functional_atoms_rebuilt=[True, False, False],
                   query_modelled_residue=[False, True, False])
        data = {}
        for key in FIELDS['pinder']:
            dtype = bool if 'mask' in key or key == 'interface' else (
                np.int32 if key in ('neighbors', 'switch', 'query_residue', 'query_group',
                                    'site_residue', 'site_type', 'site_neighbors', 'site_switch', 'query_site')
                else np.float32)
            data[key] = np.ones(gp._raw_shape(key, row), dtype=dtype)
        data['query_residue'] = data['query_site'] = np.arange(3, dtype=np.int32)
        data['site_residue'] = np.arange(3, dtype=np.int32)
        data['targets'] = np.arange(6, dtype=np.float32).reshape(2, 3)
        raw[source] = data
        manifests[source] = dict(dataset=source, data_kind='paired', records=[row],
                                 store=str(tmp_path/source), store_verification_sha256='verified',
                                 bucket_policy=policy.to_json(), capacities={'4': capacity})

    class Store:
        def __init__(self, path):
            self.path = Path(path)
            self.source = self.path.name
            self.metadata = dict(dataset=self.source, data_kind='paired')
            self.fields = FIELDS['pinder']

        def raw(self, cid):
            assert cid == 'record'
            return raw[self.source]

        def close(self): pass

    class Aux:
        verification_sha256 = 'aux'

        def __init__(self, *args): pass
        def __call__(self, cid): return np.ones((3, 2), np.float32)
        def row(self, cid): return dict(rsa=np.ones((3, 2), np.float32))
        def flags(self, cid, sides=None): return np.zeros(3, bool), np.zeros(3, bool)

    monkeypatch.setattr(pl, 'ProductionStore', Store)
    monkeypatch.setattr(pl, 'digest', lambda path: 'verified')
    monkeypatch.setattr(v7, 'PackedAux', Aux)
    rows = {s+':record': {**m['records'][0], 'id': s+':record'} for s, m in manifests.items()}
    pool = SimpleNamespace(manifests=manifests, paired=list(manifests), rows=rows,
                           policy=policy, eval_policy=policy,
                           capacities={'4': capacity}, eval_capacities={'4': capacity},
                           config={'sources': {s: {'packed_aux': str(tmp_path/s)} for s in manifests}},
                           resolve=str)
    return pool


def exact(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


@pytest.mark.parametrize('manifest_flag,override,enabled', [
    (False, None, False), (True, None, True), (False, True, True), (True, False, False),
])
def test_aux_load_applies_manifest_policy_and_constructor_override(inventory, manifest_flag, override, enabled):
    manifest = inventory.manifests['sabdab']
    manifest['exclude_rebuilt_site_labels'] = manifest_flag
    source = pl.AuxPinderSource(manifest, lambda cid: np.ones(3, np.float32),
                                config=LoaderConfig(workers=1), exclude_rebuilt_site_labels=override)
    try:
        actual = source.load(['record'])
        assert actual[2].tolist() == [[not enabled, not enabled, True, False], [False]*4, [False]*4]
        assert actual[-1].tolist() == [True, False, False]
        source.exclude_rebuilt_site_labels = False
        baseline = source.load(['record'])
        exact(actual[:2], baseline[:2])
        exact(actual[3:], baseline[3:])
        assert baseline[2][0].tolist() == [True, True, True, False]
    finally:
        source.close()


@pytest.mark.parametrize('pinder,sabdab', [(False, False), (False, True), (True, False), (True, True)])
def test_mixed_load_routes_each_sources_policy_and_keeps_batch_order(inventory, pinder, sabdab):
    for source, enabled in [('pinder', pinder), ('sabdab', sabdab)]:
        inventory.manifests[source]['exclude_rebuilt_site_labels'] = enabled
    source = v7.MixedPaired(inventory, training=False, batch=3)
    try:
        actual = source.load(['sabdab:record', 'pinder:record'])
        assert actual[2].tolist() == [[not sabdab, not sabdab, True, False],
                                      [not pinder, not pinder, True, False], [False]*4]
        assert actual[-1].tolist() == [True, True, False]
        for native in source.sources.values(): native.exclude_rebuilt_site_labels = False
        baseline = source.load(['sabdab:record', 'pinder:record'])
        exact(actual[:2], baseline[:2])
        exact(actual[3:], baseline[3:])
        if not (pinder or sabdab): exact(actual, baseline)
    finally:
        source.close()


@pytest.mark.parametrize('field,value', [
    ('query_functional_atoms_rebuilt', None), ('query_modelled_residue', None),
    ('query_functional_atoms_rebuilt', [True]), ('query_modelled_residue', ['false']*3),
])
@pytest.mark.parametrize('mixed', [False, True])
def test_enabled_load_rejects_missing_or_malformed_repair_provenance(inventory, field, value, mixed):
    manifest = inventory.manifests['sabdab']
    manifest['exclude_rebuilt_site_labels'] = True
    row = manifest['records'][0]
    if value is None: row.pop(field)
    else: row[field] = value
    source = (v7.MixedPaired(inventory, training=False, batch=3) if mixed else
              pl.AuxPinderSource(manifest, lambda cid: np.ones(3, np.float32)))
    try:
        with pytest.raises(ValueError, match='query inventory'):
            source.load(['sabdab:record' if mixed else 'record'])
    finally:
        source.close()


@pytest.mark.parametrize('field,value', [
    ('source', None), ('source', 'pinder'), ('source_native_id', None),
    ('source_native_id', 'wrong-record'), ('q', 2),
])
def test_mixed_enabled_policy_rejects_bad_record_routing(inventory, field, value):
    inventory.manifests['sabdab']['exclude_rebuilt_site_labels'] = True
    # Aggregate rows are copies: neither missing nor contradictory provenance may
    # select another source's policy or replace the native repair inventory.
    inventory.rows = deepcopy(inventory.rows)
    if value is None: inventory.rows['sabdab:record'].pop(field)
    else: inventory.rows['sabdab:record'][field] = value
    source = v7.MixedPaired(inventory, training=False, batch=3)
    try:
        with pytest.raises(ValueError, match='source provenance'):
            source.load(['sabdab:record'])
    finally:
        source.close()


def test_flag_off_allows_legacy_records_without_repair_provenance(inventory):
    for manifest in inventory.manifests.values():
        for row in manifest['records']:
            row.pop('query_functional_atoms_rebuilt')
            row.pop('query_modelled_residue')
    source = v7.MixedPaired(inventory, training=False, batch=3)
    try:
        assert source.load(['pinder:record', 'sabdab:record'])[2].tolist() == [
            [True, True, True, False], [True, True, True, False], [False]*4]
    finally:
        source.close()
