"""Route the unchanged pool-v5 packer to native SAbDab graphs and auxiliaries.

No packing, NaN-own, interface label, or AUROC definition is changed.
Run after run_pesto_gpu.py on Isambard; this does not enable training.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain import production_residue as pr
from pkatrain.production_v7 import PackedAux


def json_finite(value):
    # The unchanged v5 packer reports NaN positive_rate for uncomputed own_*
    # scores. Keep its sanity.json untouched; use null in the strict audit JSON.
    if isinstance(value, dict): return {k:json_finite(v) for k,v in value.items()}
    if isinstance(value, list): return [json_finite(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def main():
    require_compute(threads=4, allow_comp1400=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--pesto-prefix', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    bundle = Path(args.bundle)
    here = Path(__file__).parent
    records = json.loads((bundle/'config/sabdab.json').read_text())['records']
    records = {r['id']:r for r in records if r['split']=='val' or r['split']=='train' and r['min_fraction']<=.5+1e-12}
    table = PackedAux(bundle/'sabdab/aux', records)
    with np.load(args.pesto_prefix+'.npz') as result:
        ids = result['ids'].astype(str)
        assert set(ids) == set(records) and len(ids) == 3414
        offsets = result['offsets']
        assert np.array_equal(np.diff(offsets), [records[c]['n'] for c in ids])
        total = int(offsets[-1])
        own_prefix = str(Path(args.pesto_prefix).parent/'own-nan')
        np.savez(own_prefix+'.npz', ids=ids, offsets=offsets,
            own_edgemax=np.full(total,np.nan,np.float32), own_dburial=np.full(total,np.nan,np.float32),
            run=np.asarray('none (v7sabdab: own-model oracle not computed; NaN)'))
    # Same implementation and schema as pool-v5, with source dispatch only.
    os.environ['PKABENCH_RUNTIME'] = str(bundle)
    spec = importlib.util.spec_from_file_location('pool_v5_builder',here/'build_store_v5.py')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    builder.ResidueTable = lambda root: table
    builder.output = lambda root, dataset: bundle/'sabdab/graphs'
    sys.argv = [str(here/'build_store_v5.py'), args.pesto_prefix, own_prefix, args.output]
    builder.main()
    store = pr.HotspotStore(args.output)
    assert set(store.ids) == set(records)
    fallback = []
    not_fully_scored = []
    for cid, row in records.items():
        record = store.record(cid)
        assert record is not None and len(record['pesto']) == row['n']
        assert np.isnan(record['own_edgemax']).all() and np.isnan(record['own_dburial']).all()
        if not np.isfinite(record['pesto']).all():
            not_fully_scored.append(dict(id=cid, split=row['split'], unscored=int((~np.isfinite(record['pesto'])).sum())))
        if row['split']=='train':
            _, stats = pr.hotspot_keep(table.row(cid), record, 'pesto', .5, 0., np.random.default_rng(17))
            if stats[2]: fallback.append(cid)
    sanity = json.loads((Path(args.output)/'sanity.json').read_text())
    assert sanity['val_complexes'] == 573 and not fallback
    atomic_json(Path(args.output).parent/'pesto-audit.json',dict(
        passed=not not_fully_scored, records=3414, train_records=2841, validation_records=573,
        sabdab_train_asym50_fallback_uses=len(fallback), fallback_exceptions=fallback,
        not_fully_scored=not_fully_scored, sanity=json_finite(sanity),
        runner_sha256=digest(here/'run_pesto_gpu.py'), pool_v5_builder_sha256=digest(here/'build_store_v5.py'),
        uniprot_guards='pending; this job does not change chain metadata or POOL_CONFIG',
        four_arm_smokes='pending new UniProt config',preflight='pending new UniProt config',training_submitted=False))
    if not_fully_scored: raise RuntimeError('Unscored PeSTo residues; inspect pesto-audit.json and pesto-sabdab.tsv')


if __name__ == '__main__': main()
