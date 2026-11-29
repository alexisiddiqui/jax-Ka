"""Freeze AFDB candidate coverage without confusing lookup with qualification."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.parquet as pq

from pkabench.runtime import atomic_json, digest, require_compute


def reference_map(item):
    """Read deposited accession annotations; sequence qualification is later."""
    pdb, path, *raw = item
    from biotite.structure.io import pdbx
    if not raw and not Path(path).exists():
        return pdb, {}, {}, 'source_not_cached'
    try:
        with (io.StringIO(raw[0].decode()) if raw else gzip.open(path, 'rt')) as stream:
            block = pdbx.CIFFile.read(stream).block
        refs = {}
        if 'struct_ref' in block:
            cat = block['struct_ref']
            for i in range(cat.row_count):
                if str(cat['db_name'].as_array(str)[i]).upper() in {'UNP', 'UNIPROT'}:
                    acc = str(cat['pdbx_db_accession'].as_array(str)[i]) if 'pdbx_db_accession' in cat else ''
                    if acc not in {'', '.', '?'}:
                        refs[str(cat['id'].as_array(str)[i])] = acc
        authors = defaultdict(set)
        if 'struct_ref_seq' in block:
            cat = block['struct_ref_seq']
            for i in range(cat.row_count):
                acc = refs.get(str(cat['ref_id'].as_array(str)[i]))
                if acc and 'pdbx_strand_id' in cat:
                    for chain in str(cat['pdbx_strand_id'].as_array(str)[i]).split(','):
                        authors[chain.strip()].add(acc)
        labels = defaultdict(set)
        if 'atom_site' in block:
            cat = block['atom_site']
            for label, author in set(zip(cat['label_asym_id'].as_array(str), cat['auth_asym_id'].as_array(str))):
                labels[str(label)].update(authors.get(str(author), set()))
        return pdb, {k: sorted(v) for k, v in authors.items()}, {k: sorted(v) for k, v in labels.items()}, 'cached_cif_annotation'
    except Exception as exc:
        return pdb, {}, {}, 'mapping_error:' + type(exc).__name__ + ':' + str(exc)[:120]


@lru_cache(maxsize=1)
def prepared_store(path):
    from pkatrain.augmentation_store import AugmentationStore
    return AugmentationStore(path)


def sabdab_reference(item):
    uid, path = item
    frame = prepared_store(path).raw(uid)
    return reference_map((uid, '', frame['arrays']['source_cif'].tobytes()))


def run(args):
    require_compute(threads=args.workers + 1)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'manifest.json').exists():
        raise FileExistsError('Immutable census already exists')
    members = pq.read_table(args.pools / 'membership.parquet').to_pylist()
    native = {r['unit_id']: r for r in pq.read_table(args.audit / 'existing-native/units.parquet').to_pylist()}
    sabdab = {r['unit_id']: r for r in pq.read_table(args.audit / 'sabdab/units.parquet').to_pylist()}
    with args.afdb_manifest.open() as stream:
        models = {r['accession']: r for r in csv.DictReader(stream, delimiter='\t')}
    historical = json.loads(args.legacy_inventory.read_text())['store-apo-v1']
    attempted = {r['complex_id']: r for r in historical['manifest']}
    pdbs = sorted({r['id'][8:12] if r['source'] == 'sabdab' else r['id'][:4] for r in members if r['source'] != 'pinder' or '--' not in r['id']})
    tasks = [(p, str(args.runtime / 'pretraining/pkpdb-v1/structures' / p[1:3] / (p + '.cif.gz'))) for p in pdbs]
    checkpoint = args.output / 'accession-mappings.json'
    old = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    if old.get('schema_version') == 2:
        mappings = old['results']
    else:
        mappings = {}
        with ProcessPoolExecutor(args.workers) as pool:
            for pdb, authors, labels, status in pool.map(reference_map, tasks, chunksize=16):
                mappings[pdb] = (authors, labels, status)
                if len(mappings) % 1000 == 0:
                    print(json.dumps(dict(mapped=len(mappings), total=len(tasks), wall_s=time.monotonic()-started)), flush=True)
        atomic_json(checkpoint, dict(schema_version=2, results=mappings))
    checkpoint = args.output / 'sabdab-accession-mappings.json'
    if checkpoint.exists():
        sabdab_maps = json.loads(checkpoint.read_text())
    else:
        tasks = [(r['unit_id'], str(args.audit / 'sabdab/prepared')) for r in members if r['source'] == 'sabdab']
        with ProcessPoolExecutor(args.workers) as pool:
            sabdab_maps = {uid:(a,l,status) for uid,a,l,status in pool.map(sabdab_reference,tasks,chunksize=8)}
        atomic_json(checkpoint, sabdab_maps)
    rows = []
    for member in members:
        uid, source, cid = member['unit_id'], member['source'], member['id']
        context = (sabdab if source == 'sabdab' else native)[uid]
        if context['status'] not in {'checked', 'prepared'}:
            raise ValueError('Native unit is not qualified: ' + uid)
        side_map = {r['chain']: r['side'] for r in context.get('side_by_chain') or []}
        fv = None
        if source == 'pinder' and '--' not in cid:
            fv = json.loads((args.runtime / 'pretraining/pinder-pkai-fv-v1/entries' / cid / 'structure.json').read_text())
        chains = []
        for ordinal, chain in enumerate(context['chains']):
            name = chain.get('chain_id', chain.get('chain'))
            side = side_map.get(name)
            kind = 'antibody' if source == 'sabdab' and side == 'A' or context.get('input_scope_id') == 'v6c-native-observed-Fv-coordinates' and name in {'H', 'L'} else ('antigen' if source == 'sabdab' and side == 'B' else 'general_or_unresolved')
            if source == 'pinder' and fv is None:
                if side not in {'A', 'B'}:
                    raise ValueError('PINDER side mapping missing: ' + uid)
                accession = cid.split('--')[0 if side == 'A' else 1].split('_')[-1]
                accessions = [] if accession == 'UNDEFINED' else [accession]
                mapping_status = 'pinder_catalogue_accession'
            elif fv is not None:
                author_map, label_map, mapping_status = mappings[cid[:4]]
                assembly = fv['assembly']; own = fv['chosen_own_family']
                field = 'RCSB_antigen_chain' if name == 'G' else ('RCSB_own_chain' if name == own else 'RCSB_partner_chain')
                accessions = author_map.get(assembly.get(field, ''), [])
                mapping_status = 'fv_source_author_' + mapping_status
            else:
                pdb = cid[:4] if source == 'pkpdb' else context['pdb_id']
                author_map, label_map, mapping_status = sabdab_maps[uid] if source == 'sabdab' else mappings[pdb]
                if source == 'sabdab' and not author_map:
                    author_map, label_map, mapping_status = mappings[pdb]
                accessions = sorted({a for c in chain.get('source_author_chains', []) for a in author_map.get(c, [])}) if source == 'sabdab' else label_map.get(name, [])
            candidates = []
            for acc in accessions:
                old = models.get(acc)
                status = 'unqueried' if old is None else ('cached' if old['status'] == 'ok' else 'historical_absent')
                candidates.append(dict(accession=acc, availability=status, legacy=old))
            sequence = chain['sequence']
            chains.append(dict(chain=name, ordinal=ordinal, side=side or 'assembly', chain_class=kind,
                sequence=sequence, sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
                residues=len(sequence), author_chains=chain.get('source_author_chains', []),
                accession_mapping_status=mapping_status, candidates=candidates))
        prior = attempted.get(cid) if source == 'pinder' else None
        rows.append(dict(**member, native_context_sha256=context.get('prepared_student_context_sha256', context.get('native_coordinate_sha256')),
            input_scope_id=context.get('input_scope_id', context.get('scope_policy')),
            chains=chains, input_pins=context.get('input_pins') or [],
            prior_af_status='not_attempted' if prior is None else ('stored' if prior['stored'] == '1' else 'attempted_no_record'),
            prior_af_pattern=prior['apo_ok'] if prior else None,
            antibody_role_status='proven' if source == 'sabdab' or any(c['chain_class'] == 'antibody' for c in chains) else 'not_assigned_from_component_label'))
    if len({r['unit_id'] for r in rows}) != len(members):
        raise ValueError('Duplicate native ownership')
    output = args.output / 'units.parquet'
    pq.write_table(pa.Table.from_pylist(rows), output, compression='zstd')
    summaries = {}
    for source in ['pinder', 'sabdab', 'pkpdb']:
        subset = [r for r in rows if r['source'] == source]
        chains = [c for r in subset for c in r['chains']]
        summaries[source] = dict(units=len(subset), chains=len(chains), roles=dict(Counter(r['operational_role'] for r in subset)),
            chain_classes=dict(Counter(c['chain_class'] for c in chains)),
            chains_with_accession=sum(bool(c['candidates']) for c in chains),
            chains_with_cached_candidate=sum(any(x['availability'] == 'cached' for x in c['candidates']) for c in chains),
            units_with_cached_candidate=sum(any(x['availability'] == 'cached' for c in r['chains'] for x in c['candidates']) for r in subset),
            accession_status=dict(Counter(x['availability'] for c in chains for x in c['candidates'])),
            mapping_status=dict(Counter(c['accession_mapping_status'] for c in chains)))
    pins = {str(p): digest(p) for p in [args.pools / 'membership.parquet', args.afdb_manifest, args.legacy_inventory,
        args.audit / 'existing-native/units.parquet', args.audit / 'sabdab/units.parquet']}
    summary = dict(status='candidate_census_complete', units=len(rows), datasets=summaries,
        availability_is_not_sequence_or_geometry_qualification=True, lookup_scope='cached catalogue and deposited CIF accession annotations; unknowns remain explicit',
        workers=args.workers, wall_s=time.monotonic() - started, release_active=False, full_release_built=False)
    atomic_json(args.output / 'summary.json', summary)
    atomic_json(args.output / 'manifest.json', dict(kind='afdb-v7-candidate-census-v1', inputs=pins,
        files={'units.parquet': digest(output), 'summary.json': digest(args.output / 'summary.json')}))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['pools', 'audit', 'runtime', 'afdb-manifest', 'legacy-inventory', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--workers', type=int, default=16)
    run(p.parse_args())
