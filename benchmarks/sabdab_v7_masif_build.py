"""Packed native SAbDab A/B inventory, production qualification and release."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from pkabench.runtime import atomic_json, digest, require_compute
from pkabench.sabdab_units import PREPARATION_POLICY, surface_inventory
from pkatrain.augmentation_store import AugmentationStore, ReleaseWriter, FORMAT, verify_records
from pkatrain.masif_store import MaSIFStore
from masif_annotation_pilot import export_native
from masif_cache_audit import inspect_arrays
from masif_paper_runtime import PROFILE
from masif_surface_quality import SURFACE_POLICY


def read(path):
    return json.loads(Path(path).read_text())


def check_surface(item, record, checkpoint, runtime):
    """Apply the same checks to new, canary and reused native frames."""
    meta, arrays = record['metadata'], record['arrays']
    for key in ['dataset', 'cid', 'split', 'state', 'group', 'prepared_unit']:
        if meta.get(key) != item[key]:
            raise ValueError('Native surface provenance differs: ' + item['id'] + ' ' + key)
    receipt = meta['receipt']
    if receipt.get('status') != 'complete' or receipt.get('preprocessing_profile') != PROFILE:
        raise ValueError('Incomplete or incompatible native surface')
    if receipt.get('checkpoint_sha256') != checkpoint or receipt.get('paper_runtime_sha256') != runtime:
        raise ValueError('Native surface model/runtime pins differ')
    from masif_native_recovery import REPAIRED_SURFACE_POLICY, validate_completion
    policy = receipt.get('surface_policy')
    if policy == REPAIRED_SURFACE_POLICY:
        proof = receipt.get('native_completion', {})
        if not proof.get('pdb2pqr_repair_limit_unchanged'):
            raise ValueError('Native completion relaxed the PARSE repair limit')
        native = arrays['native_input_pdb'].tobytes(); completed = arrays['completed_input_pdb'].tobytes()
        if hashlib.sha256(native).hexdigest() != proof.get('native_input_sha256') or hashlib.sha256(completed).hexdigest() != proof.get('completed_input_sha256'):
            raise ValueError('Native completion byte evidence differs')
        with tempfile.TemporaryDirectory(prefix='sabdab-completion-verification-') as directory:
            path = Path(directory) / 'native.pdb'
            exported = export_native(Path('.'), item, path, surface_policy=SURFACE_POLICY)
            if path.read_bytes() != native:
                raise ValueError('Completed surface does not correspond to the frozen native coordinates')
        checks = validate_completion(native.decode(), completed.decode())
        if checks['added_heavy_atoms'] != proof.get('added_heavy_atoms'):
            raise ValueError('Native completion atom identities differ')
    elif policy != SURFACE_POLICY:
        raise ValueError('Native surface preparation policy differs')
    if receipt.get('reference_patches_checked') != 3 or receipt.get('descriptor_max_reference_error', 1) > 1e-4:
        raise ValueError('GPU/TF reference validation missing or failed')
    for attempt in receipt.get('msms_atom_order_recovery', []):
        transform = attempt.get('rigid_sampling_transform')
        if transform is not None:
            rotation = np.asarray(transform['rotation']); center = np.asarray(transform['center'])
            error = transform['native_roundtrip_max_error_A']
            if (rotation.shape != (3,3) or center.shape != (3,) or not np.isfinite(rotation).all() or
                not np.isfinite(center).all() or not np.isfinite(error) or error > 1e-7 or
                not np.allclose(rotation.T @ rotation,np.eye(3),atol=1e-12,rtol=0) or
                not np.isclose(np.linalg.det(rotation),1.,atol=1e-12,rtol=0)):
                raise ValueError('Invalid native-geometry MSMS sampling transform')
    if arrays['canonical_residue_ids'].tolist() != item['canonical_residue_ids']:
        raise ValueError('Native surface canonical residue selection differs')
    if arrays['canonical_residue_ids'].dtype.kind not in 'iu' or arrays['owner'].dtype.kind not in 'iu':
        raise ValueError('Native surface residue mapping must be integer')
    hard, review, metrics = inspect_arrays(arrays)
    if hard:
        raise ValueError('Invalid native surface ' + item['id'] + ': ' + repr(hard))
    if not (np.linalg.norm(arrays['descriptors'], axis=1) > 1e-6).all():
        raise ValueError('Empty native surface fingerprint')
    return dict(id=item['id'], surface_policy=policy, review_flags=review, metrics=metrics,
        reference_error=receipt['descriptor_max_reference_error'])


def choose_canary(views, reused, count=16):
    """Whole paired assemblies, including four large-antigen stress cases."""
    by_parent = defaultdict(list)
    for item in views:
        by_parent[item['cid']].append(item)
    candidates = {cid: items for cid, items in by_parent.items()
        if not any(i['id'] in reused for i in items)}
    selected = {}
    large = sorted([(cid, items) for cid, items in candidates.items() if max(i['n'] for i in items) > 1024],
        key=lambda pair: (max(i['n'] for i in pair[1]), pair[0]))
    for index in np.linspace(0, len(large) - 1, min(4, len(large)), dtype=int):
        cid, items = large[int(index)]; selected[cid] = items
    cells = defaultdict(list)
    for cid, items in candidates.items():
        if max(i['n'] for i in items) > 1024:
            continue
        n = max(i['n'] for i in items)
        bucket = next(b for b in [128, 256, 512, 768, 1024] if n <= b)
        cells[items[0]['split'], bucket].append((cid, items))
    for key, values in sorted(cells.items()):
        values.sort(key=lambda p: (max(i['n'] for i in p[1]), p[0]))
        cid, items = values[len(values) // 2]; selected[cid] = items
    for cid, items in sorted(candidates.items()):
        if len(selected) >= count:
            break
        if max(i['n'] for i in items) > 1024:
            continue
        selected.setdefault(cid, items)
    if len(selected) != count:
        raise ValueError('Canary assembly count differs')
    return sorted((i for items in selected.values() for i in items), key=lambda i: i['id'])


def write_inventory(path, parents, views, pins):
    ids = {i['cid'] for i in views}
    atomic_json(path, dict(format='sabdab-native-surface-inventory-v1',
        units=[p for p in parents if p['unit_id'].split(':', 1)[1] in ids],
        surface_units=sorted(views, key=lambda i: i['id']), source_pins=pins, states=['A', 'B'], release_active=False))


def prepare(args):
    import pyarrow.parquet as pq
    root = args.root
    if (root / 'plan.json').exists():
        raise FileExistsError('Immutable build plan already exists')
    root.mkdir(parents=True, exist_ok=True)
    training = root.parent / 'sabdab-v7-native-training-v1'
    prepared_path = root.parent / 'sabdab-v7-build-audit-v1/sabdab/prepared'
    graph_manifest = training / 'candidate-manifests-v2/sabdab.json'
    graph_rows = {r['id']: r for r in read(graph_manifest)['records']}
    members_path = training / 'pools-v2/membership.parquet'
    members = [r for r in pq.read_table(members_path).to_pylist() if r['source'] == 'sabdab']
    pins = {str(p): digest(p) for p in [members_path, graph_manifest, prepared_path / 'manifest.json']}
    parents, views = [], []
    with AugmentationStore(prepared_path) as store:
        for member in sorted(members, key=lambda m: m['id']):
            uid, cid = member['unit_id'], member['id']
            frame = store.raw(uid); meta = frame['metadata']['structure']; graph = graph_rows[cid]
            if meta['native_coordinate_sha256'] != graph['native_coordinate_sha256']:
                raise ValueError('Graph/preparation native context differs')
            ref = dict(prepared_format='sabdab-packed-native-v1', source='sabdab', unit_id=uid,
                prepared_store=str(prepared_path), prepared_manifest_sha256=pins[str(prepared_path / 'manifest.json')],
                prepared_frame_sha256=store.by_id[uid]['sha256'], native_coordinate_sha256=meta['native_coordinate_sha256'],
                n=len(meta['residue_map']), component=meta['native_component'],
                native_source_split=meta['native_source_split'], split=member['operational_role'])
            parents.append(dict(ref, operational_group=member['group']))
            for state, role in [('A', 'Ab'), ('B', 'Ag')]:
                canonical = [i for i, r in enumerate(meta['residue_map']) if r['side'] == state]
                item = dict(id='sabdab/' + cid + '/' + state, dataset='sabdab', cid=cid, state=state, role=role,
                    split=graph['split'], group=member['group'], family='sabdab_' + role, n=len(canonical),
                    canonical_residue_ids=canonical, prepared_unit=ref, unit_policy=PREPARATION_POLICY,
                    native_source_split=meta['native_source_split'])
                views.append(item)
    if len(views) != 2 * len(members) or len(views) != 9438:
        raise ValueError('Final native SAbDab pool differs from reviewed candidate')
    runtime_manifest = read(args.paper_runtime / 'manifest.json')
    profile = dict(checkpoint=runtime_manifest['checkpoint_sha256'], runtime=digest(args.paper_runtime / 'manifest.json'))
    pilot = root.parent / 'sabdab-v7-native-annotation-pilot-v1/masif-qualified-v1'
    proofs = {r['unit_id']: r for r in read(root.parent / 'sabdab-v7-build-audit-v1/reuse/pilot-reuse.json')['verified']}
    reused = []; reuse_checks = []
    lookup = {i['id']: i for i in views}
    with AugmentationStore(pilot) as old, ReleaseWriter(root / 'reuse/fingerprints',
            dict(kind='sabdab-native-verified-surface-reuse-v1', source_manifest_sha256=digest(pilot / 'manifest.json')),
            zstd_level=1) as writer, tempfile.TemporaryDirectory(prefix='sabdab-surface-reuse-') as temporary:
        for rid in sorted(old.by_id.keys() & lookup.keys()):
            item = lookup[rid]; proof = proofs.get(item['prepared_unit']['unit_id'])
            if proof is None or proof['native_coordinate_sha256'] != item['prepared_unit']['native_coordinate_sha256']:
                continue
            record = old.raw(rid)
            if record['arrays']['canonical_residue_ids'].tolist() != item['canonical_residue_ids']:
                continue
            old_info = export_native(args.runtime, record['metadata'], Path(temporary) / 'old.pdb', surface_policy=SURFACE_POLICY)
            new_info = export_native(args.runtime, item, Path(temporary) / 'new.pdb', surface_policy=SURFACE_POLICY)
            if old_info['pdb_sha256'] != new_info['pdb_sha256']:
                raise ValueError('Prior native surface export differs from packed context: ' + rid)
            meta = dict(record['metadata'], **item,
                reuse=dict(store=str(pilot), frame_sha256=old.by_id[rid]['sha256'],
                    original_prepared_unit=record['metadata']['prepared_unit'], exact_export_sha256=new_info['pdb_sha256']))
            check_surface(item, dict(metadata=meta, arrays=record['arrays']), **profile)
            writer.add(rid, meta, record['arrays'], summary=item); reused.append(rid)
            reuse_checks.append(dict(id=rid, exact_export_sha256=new_info['pdb_sha256']))
        writer.finish(expected_ids=reused)
    write_inventory(root / 'inventory.json', parents, views, pins)
    canary = choose_canary(views, set(reused))
    write_inventory(root / 'canary.json', parents, canary, pins)
    groups = {}
    for name, selected in [('canary-normal', [i for i in canary if i['n'] <= 1024]),
                           ('canary-large', [i for i in canary if i['n'] > 1024])]:
        write_inventory(root / (name + '.json'), parents, selected, pins)
        groups[name] = len(selected)
    done = set(reused) | {i['id'] for i in canary}
    capacities = dict(amd651=20, amd652=20, general601=3, general605=3, general606=2)
    tasks = {k: [] for k in [*capacities, 'large651', 'large652']}; loads = {k: 0. for k in tasks}
    for item in sorted([i for i in views if i['id'] not in done], key=lambda i: (-i['n'], i['id'])):
        options = ['large651', 'large652'] if item['n'] > 1024 else list(capacities)
        group = min(options, key=lambda k: loads[k] / capacities.get(k, 1))
        tasks[group].append(item); loads[group] += item['n'] ** 1.4
    for group, selected in tasks.items():
        write_inventory(root / (group + '.json'), parents, selected, pins); groups[group] = len(selected)
    plan = dict(status='native_sabdab_surface_inventory_frozen', native_complexes=len(parents),
        roles=dict(Counter(p['split'] for p in parents)), surfaces=len(views), reused_surfaces=len(reused),
        new_surfaces=len(views) - len(reused), canary_surfaces=len(canary), shard_counts=groups,
        reuse_checks=reuse_checks, source_pins=pins, scientific_profile=profile,
        inventory_sha256=digest(root / 'inventory.json'), canary_inventory_sha256=digest(root / 'canary.json'),
        build_inventory_pins={name: digest(root / (name + '.json')) for name in groups},
        gpu_cap=2, comp1400_cpu_cap=16, preparation_on_comp1400=False, release_active=False)
    atomic_json(root / 'plan.json', plan)
    print(json.dumps({k: plan[k] for k in ['status', 'native_complexes', 'surfaces', 'reused_surfaces', 'shard_counts']}, indent=2), flush=True)


def qualify(args):
    root = args.root; plan = read(root / 'plan.json'); started = time.monotonic()
    scope = args.scope
    report_path = getattr(args, 'report', None) or root / (scope + '-qualification.json')
    inventory_path = root / ('canary.json' if scope == 'canary' else 'inventory.json')
    if digest(inventory_path) != plan['canary_inventory_sha256' if scope == 'canary' else 'inventory_sha256']:
        raise ValueError('Frozen native inventory changed')
    inventory = read(inventory_path); items, _ = surface_inventory(inventory_path)
    expected = {i['id']: i for i in items}
    groups = ['canary-normal', 'canary-large']
    if scope == 'full':
        groups += ['amd651', 'amd652', 'general601', 'general605', 'general606', 'large651', 'large652']
    paths = [root / 'build' / g / 'fingerprints' for g in groups if plan['shard_counts'][g]]
    if scope == 'full':
        paths.append(root / 'reuse/fingerprints')
        paths.extend(getattr(args, 'extra_build', None) or [])
    target = root / ('canary-qualified' if scope == 'canary' else 'release')
    if target.exists():
        raise FileExistsError('Immutable qualified surface release exists')
    stores = []; selected = {}; source_pins = {}; failures = []; absent_builds = []
    try:
        for path in paths:
            if not (path / 'manifest.json').exists():
                absent_builds.append(str(path)); continue
            store = AugmentationStore(path); stores.append(store)
            source_pins[str(path)] = digest(path / 'manifest.json')
            for rid in store.by_id:
                if rid in selected or rid not in expected:
                    raise ValueError('Duplicate/foreign surface in build: ' + rid)
                selected[rid] = store
        missing = sorted(expected.keys() - selected.keys())
        holds = {}
        if getattr(args, 'hold_report', None):
            declared = read(args.hold_report)
            if declared['source_inventory_sha256'] != digest(inventory_path):
                raise ValueError('Feature holds refer to a different native pool')
            for entry in declared['holds']:
                uid = entry['unit_id']; cid = uid.split(':', 1)[1]
                if not entry.get('reason') or not entry.get('evidence_sha256') or cid in holds:
                    raise ValueError('Feature hold lacks unique diagnostic evidence')
                if digest(entry['evidence_path']) != entry['evidence_sha256']:
                    raise ValueError('Feature hold diagnostic evidence changed')
                affected = [rid for rid in missing if expected[rid]['cid'] == cid]
                if not affected or set(affected) != set(entry['missing_surface_ids']):
                    raise ValueError('Feature hold does not exactly match missing native surfaces')
                for rid in affected:
                    ref = expected[rid]['prepared_unit']
                    if ref['unit_id'] != uid or ref['native_coordinate_sha256'] != entry['native_coordinate_sha256']:
                        raise ValueError('Feature hold changes native identity or coordinate context')
                holds[cid] = entry
        undeclared = [rid for rid in missing if expected[rid]['cid'] not in holds]
        if undeclared:
            atomic_json(report_path, dict(status='incomplete', missing_surfaces=missing,
                release_active=False, source_manifests=source_pins, absent_builds=absent_builds))
            raise ValueError('Surface build has undeclared missing surfaces: ' + str(len(undeclared)))
        expected = {rid: item for rid, item in expected.items() if item['cid'] not in holds}
        pending = root / ('.' + target.name + '-pending-' + str(os.getpid())); pending.mkdir()
        rows = []; checks = []; shard_index = 0; position = 0; stream = None
        try:
            for rid in sorted(expected):
                store = selected[rid]; row = store.by_id[rid]
                record = store.raw(rid)
                try:
                    checks.append(check_surface(expected[rid], record, **plan['scientific_profile']))
                except ValueError as error:
                    failures.append(dict(id=rid, error=str(error))); continue
                row = dict(row, summary=dict(row['summary'], surface_policy=record['metadata']['receipt']['surface_policy']))
                if stream is None or position + row['bytes'] > 2 * 1024 ** 3:
                    if stream is not None:
                        stream.close(); shard_index += 1
                    name = 'records-%05d.bin' % shard_index; stream = (pending / name).open('wb'); position = 0
                with (store.path / row['shard']).open('rb') as source:
                    source.seek(row['offset']); blob = source.read(row['bytes'])
                if hashlib.sha256(blob).hexdigest() != row['sha256']:
                    raise ValueError('Compressed native frame changed')
                stream.write(blob); rows.append(dict(row, shard=name, offset=position)); position += len(blob)
            if failures:
                atomic_json(report_path, dict(status='failed', failures=failures, release_active=False))
                raise ValueError('Native surface qualification failed: ' + str(len(failures)))
        finally:
            if stream is not None:
                stream.close()
        coverage = []
        for parent in inventory['units']:
            cid = parent['unit_id'].split(':', 1)[1]
            coverage.append(dict(dataset='sabdab', cid=cid, split={'train': 'train', 'validation': 'val'}[parent['split']],
                group=parent['operational_group'], status='held' if cid in holds else 'covered',
                reasons=[holds[cid]['reason']] if cid in holds else [], canonical_residues=parent['n'],
                native_coordinate_sha256=parent['native_coordinate_sha256'],
                required_units=[dict(id='sabdab/' + cid + '/' + s, state=s, role=r) for s, r in [('A', 'Ab'), ('B', 'Ag')]]))
        atomic_json(pending / 'index.json', dict(format=FORMAT, records=rows))
        verification = verify_records(pending, rows); atomic_json(pending / 'verification.json', verification)
        atomic_json(pending / 'coverage.json', dict(format='masif-native-assembly-coverage-v1', parents=coverage,
            source_inventory_sha256=digest(inventory_path), pilot_only=scope == 'canary', release_active=False))
        atomic_json(pending / 'policy.json', dict(name='sabdab-v7-native-biological-partner-surfaces-v1',
            states=['A', 'B'], surface_policy='per-record-receipt-and-index',
            registered_surface_policies=[SURFACE_POLICY, 'terminal-oxt-parse-repair-mesh-coverage-v3'],
            profile_counts=dict(Counter(c['surface_policy'] for c in checks)), preprocessing_profile=PROFILE,
            missing_features='hold complete assembly; never zero-fill or mix incomplete biological partners',
            native_completion='existing PARSE repair limit; exact observed coordinates and CCD/bond checks',
            source_input='packed canonical native preparation', source_manifests=source_pins, activation=False))
        files = dict(verification['file_digests'])
        files.update({name: digest(pending / name) for name in ['index.json', 'verification.json', 'coverage.json', 'policy.json']})
        manifest = dict(format=FORMAT, verified=True, records=len(rows), zstd_level=1, shard_bytes=2 * 1024 ** 3,
            compressed_bytes=sum(r['bytes'] for r in rows), raw_bytes=sum(r['raw_bytes'] for r in rows), files=files,
            provenance=dict(kind='sabdab-v7-native-masif-qualified-v1', scientific_profile=plan['scientific_profile'],
                source_inventory_sha256=digest(inventory_path),
                all_requested_assemblies_covered=not bool(holds),covered_assemblies=len(coverage)-len(holds),
                held_assemblies=len(holds),release_active=False))
        atomic_json(pending / 'manifest.json', manifest)
        with MaSIFStore(pending) as reader:
            for parent in coverage:
                if parent['status'] == 'held':
                    try: reader.load_assembly('sabdab', parent['cid'], split=parent['split'])
                    except KeyError: continue
                    raise ValueError('A feature-held assembly was silently admitted')
                assembly = reader.load_assembly('sabdab', parent['cid'], split=parent['split'])
                if {u['role'] for u in assembly['units']} != {'Ab', 'Ag'}:
                    raise ValueError('Incomplete native biological assembly')
        pending.rename(target)
        report = dict(status='passed_with_explicit_holds' if holds else 'passed', scope=scope,
            assemblies=len(coverage), covered_assemblies=len(coverage)-len(holds), held_assemblies=len(holds), surfaces=len(rows),
            compressed_bytes=manifest['compressed_bytes'], reader_files=len(list(target.iterdir())),
            manifest_sha256=digest(target / 'manifest.json'), source_manifests=source_pins,
            inventory_sha256=digest(inventory_path), wall_s=time.monotonic() - started,
            checks=checks, feature_holds=holds, all_requested_assemblies_covered=not bool(holds),
            hold_report_sha256=digest(args.hold_report) if getattr(args,'hold_report',None) else None,
            release_active=False, model_training_performed=False)
        atomic_json(report_path, report)
        print(json.dumps({k: report[k] for k in ['status', 'scope', 'assemblies', 'surfaces', 'compressed_bytes', 'wall_s']}, indent=2), flush=True)
    finally:
        for store in stores:
            store.close()
        if scope == 'full':
            (root / 'spool').mkdir(exist_ok=True)
            (root / 'spool/stop').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'qualify'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--scope', choices=['canary', 'full'], default='canary')
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--paper-runtime', type=Path)
    parser.add_argument('--extra-build', type=Path, action='append')
    parser.add_argument('--hold-report', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    require_compute(threads=2)
    {'prepare': prepare, 'qualify': qualify}[args.action](args)
