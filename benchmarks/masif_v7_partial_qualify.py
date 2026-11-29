"""Qualify audited partial pKPDB frames for inactive v7 reuse, without rebuilding."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain.augmentation_store import AugmentationStore
from masif_annotation_pilot import export_native
from masif_cache_audit import inspect_arrays, extent_metrics
from masif_surface_quality import SURFACE_POLICY


NATIVE = {}; RUNTIME = None; PROFILE = None


@lru_cache(maxsize=2)
def source_store(path):
    return AugmentationStore(path)


def initialise(native, runtime, profile, cpus):
    global NATIVE, RUNTIME, PROFILE
    import multiprocessing
    index = (multiprocessing.current_process()._identity[-1] - 1) % len(cpus)
    os.sched_setaffinity(0, set(cpus[index]))
    NATIVE, RUNTIME, PROFILE = native, Path(runtime), profile
    import pkatrain.production_sidechains as side
    import pkatrain.production_inputs as inputs
    side._pkpdb_atoms = lru_cache(maxsize=1)(side._pkpdb_atoms)
    inputs._residues = lru_cache(maxsize=1)(inputs._residues)


def check(task):
    uid, candidates = task; context = NATIVE[uid]; results = []
    try:
        for pin in context['input_pins']:
            if digest(pin['path']) != pin['sha256']:
                raise ValueError('Frozen current native input changed: ' + pin['path'])
    except (ValueError, OSError) as error:
        return [dict(surface_id=r['surface_id'], unit_id=uid, status='held', error=str(error)) for r in candidates]
    with tempfile.TemporaryDirectory(prefix='masif-v7-partial-', dir='/tmp') as scratch:
        for candidate in candidates:
            result = dict(candidate, status='held', native_context_sha256=context['prepared_student_context_sha256'])
            try:
                store = source_store(candidate['source_store'])
                entry = store.by_id[candidate['original_surface_id']]
                if entry['sha256'] != candidate['frame_sha256']:
                    raise ValueError('Candidate frame differs from audit')
                record = store.raw(candidate['original_surface_id']); meta = record['metadata']; arrays = record['arrays']
                if meta['dataset'] != 'pkpdb' or meta['cid'] != context['source_native_id']:
                    raise ValueError('Candidate native identity differs')
                if any(meta['receipt'].get(k) != v for k, v in PROFILE.items()):
                    raise ValueError('Candidate scientific profile differs')
                policy = candidate['surface_policy']
                if policy not in ('original-v1', SURFACE_POLICY):
                    raise ValueError('Candidate has an unregistered preparation profile')
                hard, review, metrics = inspect_arrays(arrays)
                if hard:
                    raise ValueError('Invalid candidate mesh/features: ' + repr(hard))
                path = Path(scratch) / 'input.pdb'
                exported = export_native(RUNTIME, meta, path, surface_policy=None if policy == 'original-v1' else policy)
                ids = exported['canonical_residue_ids']
                if ids != candidate['canonical_residue_ids'] or ids != arrays['canonical_residue_ids'].tolist():
                    raise ValueError('Current native canonical selection differs')
                if exported['pdb_sha256'] != meta['source']['pdb_sha256']:
                    raise ValueError('Current native preparation PDB differs from cached input')
                points = np.array([[float(line[k:k+8]) for k in [30, 38, 46]]
                    for line in path.read_text().splitlines() if line.startswith('ATOM')])
                extent = extent_metrics(arrays['vertices'], points)
                if extent['atoms_outside_bbox_plus_2A'] or extent['atoms_outside_convex_hull_plus_2A']:
                    raise ValueError('Current native atoms fail surface coverage')
                result.update(status='qualified_inactive_partial', native_export_sha256=exported['pdb_sha256'],
                    source_manifest_sha256=digest(Path(candidate['source_store']) / 'manifest.json'),
                    geometry=metrics, inherited_review_flags=review, current_native_extent=extent)
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                result['error'] = str(error)
            results.append(result)
    return results


def run(args):
    require_compute(threads=args.workers * 4)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started = time.monotonic()
    candidates = json.loads(args.candidates.read_text())['candidates']
    assert len(candidates) == len({r['surface_id'] for r in candidates})
    wanted = {r['unit_id'] for r in candidates}
    native = {r['unit_id']: r for r in pq.read_table(args.native,
        columns=['unit_id', 'source_native_id', 'prepared_student_context_sha256', 'input_pins']).to_pylist()
        if r['unit_id'] in wanted}
    assert set(native) == wanted
    by_parent = defaultdict(list)
    for row in candidates:
        by_parent[row['unit_id']].append(row)
    manifest = json.loads(args.profile.read_text())['provenance']
    profile = {k:manifest[k] for k in ['checkpoint_sha256', 'paper_runtime_sha256', 'preprocessing_profile']}
    cpus = sorted(os.sched_getaffinity(0)); groups = [cpus[i*4:(i+1)*4] for i in range(args.workers)]
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=initialise,
            initargs=(native, args.runtime, profile, groups)) as pool:
        for result in pool.map(check, sorted(by_parent.items()), chunksize=1):
            rows.extend(result)
            atomic_json(args.output / 'progress.json', dict(processed=len(rows), requested=len(candidates),
                qualified=sum(r['status'] == 'qualified_inactive_partial' for r in rows), wall_s=time.monotonic()-started))
    qualified = [r for r in rows if r['status'] == 'qualified_inactive_partial']
    atomic_json(args.output / 'results.json', dict(records=rows))
    if qualified:
        pq.write_table(pa.Table.from_pylist(qualified), args.output / 'qualified-partials.parquet', compression='zstd')
    failures = [r for r in rows if r['status'] != 'qualified_inactive_partial']
    report = dict(status='qualified_inactive_partials' if not failures else 'qualified_inactive_partials_with_holds',
        requested=len(candidates), native_assemblies=len(by_parent), qualified=len(qualified), held=len(failures), failures=failures,
        profile_counts=dict(Counter(r['surface_policy'] for r in qualified)),
        current_native_export_and_coverage_checked=True, original_profiles_retained=True,
        input_pins={str(p):digest(p) for p in [args.candidates, args.native, args.profile]},
        code_sha256=digest(__file__), output_sha256=digest(args.output / 'results.json'),
        wall_s=time.monotonic()-started, membership_modified=False, arrays_modified=False, release_active=False,
        complete_assemblies_promoted=False, GPUs_used=0, new_surface_calculations=0)
    atomic_json(args.output / 'qualification.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('failures','input_pins')}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['candidates', 'native', 'profile', 'runtime', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    run(parser.parse_args())
