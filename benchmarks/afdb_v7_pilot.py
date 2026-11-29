"""Bounded AF geometry pilot, packed native controls and inactive loader routes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import copy
import json
from pathlib import Path
import tempfile
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain.augmentation_store import AugmentationStore, ReleaseWriter
from pkatrain.afdb_augmentation import MappingPolicy, KIND, parse_model, fit_chain, assemble
from pkatrain.afdb_models import build_cache
from pkatrain.afdb_native import load_native


def read(path): return json.loads(Path(path).read_text())


def select(args):
    require_compute(threads=2)
    rows = pq.read_table(args.census / 'units.parquet').to_pylist()
    rng = np.random.default_rng(812746)
    chosen, cells = [], []
    for source in ['pinder', 'sabdab', 'pkpdb']:
        subset = [r for r in rows if r['source'] == source]
        bounds = np.quantile([r['n_res'] for r in subset], [.25, .5, .75])
        groups = defaultdict(list)
        for row in subset:
            availability = 'cached' if any(c['availability'] == 'cached' for chain in row['chains'] for c in chain['candidates']) else ('unqueried' if any(chain['candidates'] for chain in row['chains']) else 'unmapped')
            antibody = [c for c in row['chains'] if c['chain_class'] == 'antibody']
            antigens = [c for c in row['chains'] if c['chain_class'] == 'antigen']
            structure = ('single_antibody_chain' if len(antibody) == 1 else ('fv_multichain_antigen' if len(antigens)>1 else 'fv')) if antibody else (
                'antibody_component_scope_unresolved' if row['stratum']=='published_abag_component' else ('monomer' if len(row['chains']) == 1 else 'multichain'))
            cell = (row['operational_role'], structure, availability, int(np.searchsorted(bounds, row['n_res'])))
            groups[cell].append(row)
        # Stratified fixed-size sample. Each cell is disjoint, and its exact
        # population/sample sizes are retained for weighted projections.
        count = min(args.per_source, len(subset))
        if len(groups) > count: raise ValueError('Pilot budget is smaller than occupied strata')
        allocation = {k: 1 for k in groups}
        for _ in range(count - len(groups)):
            candidates = [k for k, v in groups.items() if allocation[k] < len(v)]
            weights = np.asarray([len(groups[k]) - allocation[k] for k in candidates], float)
            k = candidates[int(rng.choice(len(candidates), p=weights/weights.sum()))]
            allocation[k] += 1
        for cell in sorted(groups):
            population = sorted(groups[cell], key=lambda r: r['unit_id'])
            take = allocation[cell]
            for index in rng.choice(len(population), size=take, replace=False):
                row = copy.deepcopy(population[int(index)])
                row.update(pilot_cell='|'.join(map(str, cell)), population_weight=len(population)/take)
                chosen.append(row)
            cells.append(dict(source=source, cell=list(cell), population=len(population), sampled=take))
    args.output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(chosen), args.output/'units.parquet', compression='zstd')
    atomic_json(args.output/'manifest.json', dict(kind='afdb-stratified-pilot-v1', seed=812746,
        census_manifest_sha256=digest(args.census/'manifest.json'), sample_sha256=digest(args.output/'units.parquet'),
        units=len(chosen), cells=cells, full_release_authorized=False))
    print('Frozen pilot units:',len(chosen), flush=True)


def fetch(args):
    require_compute(threads=args.workers+1)
    rows = pq.read_table(args.sample/'units.parquet').to_pylist()
    accessions = {c['accession'] for row in rows for chain in row['chains'] for c in chain['candidates']}
    archives = {Path(p).name: str(p) for p in args.archive}
    manifest = build_cache(accessions, args.output, legacy_manifest=args.afdb_manifest, archives=archives, workers=args.workers,prior_caches=args.prior_cache)
    print(json.dumps(dict(accessions=len(accessions), records=manifest['records'], bytes=manifest['compressed_bytes'])), flush=True)


MODEL_CACHE = None
OPTIONS = None


def initialise(cache, options):
    global MODEL_CACHE, OPTIONS
    MODEL_CACHE = AugmentationStore(cache); OPTIONS = options


def build_one(row):
    started = time.monotonic(); cpu = time.process_time(); result = dict(unit_id=row['unit_id'], source=row['source'],
        n_res=row['n_res'], pilot_cell=row['pilot_cell'], population_weight=row['population_weight'])
    try:
        t = time.monotonic()
        native = load_native(row, runtime=OPTIONS['runtime'], audit=OPTIONS['audit'], native_root=OPTIONS['native_root'])
        result['native_load_s'] = time.monotonic()-t
        original = native['graph']; reports, fits, donors = [], [], []; offset = 0
        policy = MappingPolicy()
        t = time.monotonic()
        for chain in row['chains']:
            n = chain['residues']; candidates = []; report = dict(reason='no_accession_mapping', accepted=False)
            for candidate in chain['candidates']:
                acc = candidate['accession']
                frame = MODEL_CACHE.raw(acc)
                if frame['metadata']['status'] != 'available':
                    report = dict(reason=frame['metadata']['status'], accepted=False); continue
                try:
                    model = parse_model(frame['arrays']['cif'].tobytes())
                except ValueError as exc:
                    report = dict(reason='unsupported_prediction', error=str(exc), accepted=False)
                    continue
                # Unknown antibody roles are not fabricated from component IDs.
                # For that site-only context require exact sequence alignment
                # on every proposed chain, protecting unassigned CDR variants.
                strict = chain['chain_class'] == 'antibody' or row['source'] == 'pkpdb' and row['stratum'] == 'published_abag_component'
                fit, detail = fit_chain(chain['sequence'], native['residues'][offset:offset+n], model,
                    antibody=strict, policy=policy)
                if fit is not None:
                    donor = {k:frame['metadata'][k] for k in ['accession', 'donor_id', 'model_sha256', 'model_version']}
                    donor.update(model_origin=frame['metadata'].get('model_origin','canonical_afdb'),
                        prediction_tool=frame['metadata'].get('prediction_tool',''),
                        model_entry_id=frame['metadata'].get('model_entry_id'))
                    candidates.append((fit, detail, donor))
                report = detail
            if len(candidates) > 1:
                # Ambiguous accession alternatives need fragment/chimera policy;
                # do not choose a different protein simply for the best RMSD.
                fit = None; report = dict(reason='ambiguous_qualified_donors', accepted=False)
            elif candidates:
                fit, report, donor = candidates[0]; donors.append(dict(chain=chain['chain'], **donor))
            else: fit = None
            fits.append(fit); reports.append(dict(chain=chain['chain'], chain_class=chain['chain_class'], side=chain['side'], **report)); offset += n
        result['mapping_fit_s'] = time.monotonic()-t
        t = time.monotonic()
        alternate, detail = assemble(original, native['backbone'], native['chain_index'], native['residues'], native['names'],
            row['chains'], fits, paired=row['source'] != 'pkpdb', policy=policy,
            atomic_assembly=row['source']=='pkpdb' and row['stratum']=='published_abag_component')
        result['graph_rsa_s'] = time.monotonic()-t
        selected = detail.get('selected_chains', [False]*len(row['chains']))
        donors = [d for d in donors if any(c['chain'] == d['chain'] and use for c, use in zip(row['chains'], selected))]
        result.update(status=detail['reason'], chains=reports, detail=detail,
            donor_artifacts=donors, policy_sha256=policy.sha256,
            native_label_digest=native_label_digest(original),
            native_keys_sha256=hashlib_sha(native['keys']))
        metadata = dict(unit_id=row['unit_id'], source=row['source'], native_context_sha256=row['native_context_sha256'],
            membership_sha256=OPTIONS['membership_sha256'], donor_artifacts=donors, policy_sha256=policy.sha256,
            native_keys_sha256=result['native_keys_sha256'], view_kind=KIND, sidechain_ready=False,
            biological_chains=[{k:c[k] for k in ['chain','side','chain_class','residues']} for c in row['chains']],
            composition=detail.get('composition'), prediction_policy='recipient-native-scope-v1', native_labels_recomputed=False)
        metadata['geometry_context']='native_assembly' if row['source']=='pkpdb' else 'separated_biological_sides'
        metadata['chain_fits']=reports
        metadata['mapping_receipt_sha256']=hashlib_sha(reports)
        if row.get('native_adapter')=='sabdab-repair-v2':
            metadata.update(native_adapter=row['native_adapter'],native_repair_tier=native['native_repair_tier'],
                native_preparation_frame_sha256=native['native_frame_sha256'],
                native_query_policy_sha256=native['native_query_policy_sha256'],exclude_rebuilt_site_labels=True)
            if alternate is not None:alternate['native_default_query_mask']=native['native_default_query_mask'].copy()
        return result | dict(wall_s=time.monotonic()-started, cpu_s=time.process_time()-cpu), original, alternate, metadata
    except Exception as exc:
        return result | dict(status='native_or_build_error', error=type(exc).__name__+':'+str(exc), traceback=traceback.format_exc(),
            wall_s=time.monotonic()-started, cpu_s=time.process_time()-cpu), None, None, None


def hashlib_sha(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def native_label_digest(graph):
    import hashlib
    h=hashlib.sha256()
    for key in ['targets','labels','train_mask','eval_mask','query_residue','query_group']:
        if key in graph:h.update(key.encode());h.update(graph[key].tobytes())
    return h.hexdigest()


def replay_one(row):
    from pkatrain.augmentation_store import encode
    import hashlib
    result,_,alternate,metadata=build_one(row)
    if alternate is None:raise ValueError('Qualified replay did not rebuild: '+str(result))
    t=time.monotonic();frame,_=encode(dict(metadata,parent=row['unit_id']),alternate,zstd_level=1)
    result['compression_s']=time.monotonic()-t
    result['compressed_bytes']=len(frame);result['replayed_frame_sha256']=hashlib.sha256(frame).hexdigest()
    return result


def replay(args):
    require_compute(threads=args.workers+1)
    rows=pq.read_table(args.sample/'units.parquet').to_pylist()
    expected={r['unit_id']:r['frame_sha256'] for r in read(args.pilot/'results.json') if r['status']=='built'}
    chosen=[]
    for source in ['pinder','sabdab','pkpdb']:
        candidates=sorted([r for r in rows if r['source']==source and r['unit_id'] in expected],key=lambda r:(r['n_res'],r['unit_id']))
        chosen.extend(candidates[int(i)] for i in np.linspace(0,len(candidates)-1,min(8,len(candidates)),dtype=int))
    options=dict(runtime=str(args.runtime),audit=str(args.audit),native_root=str(args.native_root),
        membership_sha256=digest(args.native_root/'pools-v2/membership.parquet'))
    started=time.monotonic();measurements=[]
    with ProcessPoolExecutor(args.workers,initializer=initialise,initargs=(str(args.models),options)) as pool:
        for result in pool.map(replay_one,chosen*3,chunksize=1):
            if result['replayed_frame_sha256']!=expected[result['unit_id']]:raise ValueError('Replay arrays or provenance changed')
            measurements.append(result)
    summary=dict(status='af_geometry_worker_benchmark_complete',workers=args.workers,unique_units=len(chosen),
        tasks=len(measurements),warm_cache=True,wall_s=time.monotonic()-started,
        cpu_s=sum(r['cpu_s'] for r in measurements),compression_s=sum(r['compression_s'] for r in measurements),
        compressed_bytes=sum(r['compressed_bytes'] for r in measurements),replayed_frame_digests_identical=True,
        records=[{k:r[k] for k in ['unit_id','source','n_res','cpu_s','wall_s','compression_s','compressed_bytes']} for r in measurements])
    atomic_json(args.output,summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2),flush=True)


def build(args):
    require_compute(threads=args.workers+1)
    from pkatrain import production_graphs as pg
    rows = pq.read_table(args.sample/'units.parquet').to_pylist()
    if len(rows)>300:raise ValueError('Pilot command refuses a full-pool build')
    args.output.mkdir(parents=True, exist_ok=False)
    membership_sha = digest(args.native_root/'pools-v2/membership.parquet')
    options=dict(runtime=str(args.runtime), audit=str(args.audit), native_root=str(args.native_root), membership_sha256=membership_sha)
    results=[]; started=time.monotonic(); source_rows={r['unit_id']:r for r in rows}
    writers={}; spools={}; native_records=defaultdict(list); positions=defaultdict(dict); dtypes={}
    try:
        for source in ['pinder','sabdab','pkpdb']:
            writers[source]=ReleaseWriter(args.output/'views'/source, dict(kind=KIND, source=source,
                sample_sha256=digest(args.sample/'units.parquet'), membership_sha256=membership_sha,
                models_manifest_sha256=digest(args.models/'manifest.json'), policy_sha256=MappingPolicy().sha256,
                release_active=False, pilot_only=True),zstd_level=1)
            spools[source]=tempfile.TemporaryFile(dir='/tmp')
        with ProcessPoolExecutor(args.workers, initializer=initialise, initargs=(str(args.models),options)) as pool:
            tasks=iter(sorted(rows,key=lambda r:-r['n_res']))
            pending={pool.submit(build_one,r) for r in [next(tasks,None) for _ in range(args.workers*2)] if r is not None}
            while pending:
                done,pending=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    result,native,alternate,metadata=future.result();source=result['source'];uid=result['unit_id'];row=source_rows[uid]
                    if native is not None:
                        fields=pg.FIELDS['pkpdb' if source=='pkpdb' else 'pinder']
                        types={k:native[k].dtype.str for k in fields}
                        if source in dtypes and dtypes[source]!=types:raise ValueError('Native dtypes differ')
                        dtypes[source]=types;blob=pg.encode(native,fields,level=1);spool=spools[source]
                        positions[source][row['id']]=(spool.tell(),len(blob));spool.write(blob)
                        record=dict(id=row['id'],split='train' if row['operational_role']=='train' else 'val',n=row['n_res'],
                            k=native['neighbors'].shape[1],q=len(native['query_residue']),s=len(native['site_residue']),sk=native['site_neighbors'].shape[1],
                            arrays_sha256=pg.arrays_digest(native,fields),
                            w_burial_mean=float(np.mean(native.get('w_burial',[0]))),w_interface_mean=float(np.mean(native.get('w_interface',[0]))))
                        native_records[source].append(record)
                    if alternate is not None:
                        t=time.monotonic()
                        packed=writers[source].add(uid,metadata,alternate,summary=dict(status='built',source=source))
                        result.update(compression_write_s=time.monotonic()-t,compressed_bytes=packed['bytes'],raw_bytes=packed['raw_bytes'],frame_sha256=packed['sha256'])
                    results.append(result)
                    if len(results)%10==0:
                        atomic_json(args.output/'progress.json',dict(processed=len(results),total=len(rows),statuses=dict(Counter(r['status'] for r in results)),wall_s=time.monotonic()-started))
                        print('processed',len(results),'/',len(rows),flush=True)
                    row=next(tasks,None)
                    if row is not None:pending.add(pool.submit(build_one,row))
        for source,writer in writers.items():
            writer.finish(expected_ids=[r['unit_id'] for r in results if r['source']==source and r['status']=='built'])
            records=sorted(native_records[source],key=lambda r:r['id'])
            out=args.output/'native'/source;out.mkdir(parents=True)
            if not records:continue
            atomic_json(out/'ids.json',dict(ids=[[r['id'],r['split']] for r in records]))
            def blobs():
                for r in records:
                    offset,size=positions[source][r['id']];spools[source].seek(offset);yield spools[source].read(size)
            pg._write_store(out,source,records,dtypes[source],blobs(),{},1,
                fields=pg.FIELDS['pkpdb' if source=='pkpdb' else 'pinder'],data_kind='site_only' if source=='pkpdb' else 'paired',zstd_level=1)
        atomic_json(args.output/'results.json',results)
        summary=dict(status='af_geometry_pilot_build_complete',units=len(rows),workers=args.workers,wall_s=time.monotonic()-started,
            datasets={s:dict(attempted=sum(r['source']==s for r in results),statuses=dict(Counter(r['status'] for r in results if r['source']==s)),
                compressed_bytes=sum(r.get('compressed_bytes',0) for r in results if r['source']==s)) for s in writers},
            membership_sha256=membership_sha,release_active=False,full_release_built=False,model_training_performed=False,masif=False)
        atomic_json(args.output/'summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
    finally:
        for writer in writers.values():writer.close()
        for spool in spools.values():spool.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('select')
    for name in ['census','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--per-source',type=int,default=100);p.set_defaults(run=select)
    p=sub.add_parser('fetch')
    for name in ['sample','output','afdb-manifest']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--archive',type=Path,action='append',default=[]);p.add_argument('--prior-cache',type=Path,action='append',default=[]);p.add_argument('--workers',type=int,default=4);p.set_defaults(run=fetch)
    p=sub.add_parser('build')
    for name in ['sample','models','output','runtime','audit','native-root']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=12);p.set_defaults(run=build)
    p=sub.add_parser('replay')
    for name in ['sample','models','pilot','output','runtime','audit','native-root']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=1);p.set_defaults(run=replay)
    args=parser.parse_args();args.run(args)
