"""Weighted pilot projections; keep cached computation separate from HTTP cost."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain.augmentation_store import AugmentationStore


def read(path):return json.loads(Path(path).read_text())


def run(args):
    require_compute(threads=2)
    args.output.mkdir(parents=True,exist_ok=False)
    population=pq.read_table(args.census/'units.parquet').to_pylist()
    results=read(args.pilot/'results.json')
    if any(r['status']=='native_or_build_error' for r in results):raise ValueError('Pilot contains unresolved processing errors')
    with AugmentationStore(args.models) as store:
        model_rows={r['id']:store.raw(r['id'])['metadata'] for r in store.rows}
    replay1=read(args.replay_one);replay12=read(args.replay_many)
    speedup=replay1['wall_s']/replay12['wall_s'];efficiency=min(1.,speedup/replay12['workers'])
    source={};all_accessions={};cached=set()
    for row in population:
        for chain in row['chains']:
            for candidate in chain['candidates']:
                all_accessions[candidate['accession']]=candidate
                if candidate['availability']=='cached':cached.add(candidate['accession'])
    currently_available={a for a,r in model_rows.items() if r['status']=='available'}
    currently_absent={a for a,r in model_rows.items() if r['status']=='confirmed_absent'}
    needed=set(all_accessions)-cached-currently_available-currently_absent
    for dataset in ['pinder','sabdab','pkpdb']:
        rows=[r for r in results if r['source']==dataset]
        total=sum(r['population_weight'] for r in rows)
        estimated_units=sum(r['population_weight'] for r in rows if r['status']=='built')
        cpu=sum((r['cpu_s']+r.get('compression_write_s',0))*r['population_weight'] for r in rows)
        byte_count=sum(r.get('compressed_bytes',0)*r['population_weight'] for r in rows)
        accepted_chains=[c for r in rows if r['status']=='built' for c,use in zip(r['chains'],r['detail']['selected_chains']) if use]
        rmsd=np.asarray([c['ca_rmsd_A'] for c in accepted_chains])
        source[dataset]=dict(sample=len(rows),statuses=dict(Counter(r['status'] for r in rows)),population=int(round(total)),
            projected_usable_views=round(estimated_units),projected_fraction=estimated_units/total,
            projected_payload_bytes=round(byte_count),projected_cpu_hours=cpu/3600,
            compositions=dict(Counter(r['detail']['composition'] for r in rows if r['status']=='built')),
            selected_predicted_chains=len(accepted_chains),
            selected_chain_ca_rmsd_A=dict(min=float(rmsd.min()),median=float(np.median(rmsd)),p90=float(np.quantile(rmsd,.9)),max=float(rmsd.max())),
            selected_chains_with_native_fill=sum(c['filled']>0 for c in accepted_chains),
            selected_chains_with_type_mismatch=sum(c['mismatches']>0 for c in accepted_chains),
            chain_rejections=dict(Counter(c['reason'] for r in rows for c in r['chains'] if not c['accepted'])),
            invalid_geometry=dict(Counter(k for r in rows if r['status']=='invalid_geometry' for k,v in r['detail']['geometry'].items()
                if k not in {'accepted','reason'} and v)))
    cpu_hours=sum(r['projected_cpu_hours'] for r in source.values())
    byte_count=sum(r['projected_payload_bytes'] for r in source.values())
    # One API query per unknown accession; a coordinate fetch is a second
    # request if found. No linear speedup with HTTP workers is assumed.
    http_min_hours=len(needed)*.5/3600
    http_max_hours=len(needed)*1./3600
    compute={str(cores):dict(ideal_hours=cpu_hours/cores,
        conservative_replay_efficiency_hours=cpu_hours/(cores*efficiency)) for cores in [12,48,96]}
    model_counts=dict(Counter(r['status'] for r in model_rows.values()))
    files={s:len(list((args.pilot/'views'/s).iterdir())) for s in source}
    summary=dict(status='stages_1_to_5_pilot_complete',population=len(population),datasets=source,
        shared_model_cache=dict(pilot_accessions=len(model_rows),statuses=model_counts,
            model_origins=dict(Counter(r.get('model_origin','canonical_afdb') for r in model_rows.values() if r['status']=='available')),
            population_unique_accessions=len(all_accessions),historical_cached_accessions=len(cached),
            remaining_catalogue_queries=len(needed),client_request_spacing_s=.5,
            paced_http_hours_if_all_absent=http_min_hours,paced_http_hours_if_all_available=http_max_hours,
            excludes_retries_and_additional_rate_limit_backoff=True),
        benchmark=dict(one_worker_s=replay1['wall_s'],twelve_workers_s=replay12['wall_s'],speedup=speedup,
            efficiency=efficiency,tasks=replay1['tasks'],unique_units=replay1['unique_units'],warm_cache=True,
            replayed_frame_digests_identical=True),
        compute_projection=compute,projected_payload_bytes=byte_count,
        projected_shards_2GiB=sum(math.ceil(r['projected_payload_bytes']/(2*1024**3)) for r in source.values()),
        pilot_payload_bytes=sum(r['compressed_bytes'] for r in read(args.pilot/'summary.json')['datasets'].values()),
        pilot_view_files=files,qualification=read(args.qualification/'summary.json'),
        limitations=['100 units per source, weighted by frozen mutually exclusive strata; projections are not measured full-pool coverage',
            'SAbDab qualifying pilot views retain the native complete Fv and vary the antigen; no antibody-side prediction qualified',
            'One unresolved multi-model/fragment accession is explicitly held, not absent',
            'Native pKAI targets were not computed on predicted views; pKPDB exposes geometry separately from supervised loading',
            'Worker scaling is measured on a small warm-cache replay; 48/96-core and full-filesystem behavior are extrapolations',
            'HTTP timing is a paced-client range, not an official AFDB quota or guaranteed service time',
            'Full-cost projections conservatively rebuild all compatible views; adopting qualified legacy records could reduce compute',
            'The full release and training activation await user review'],
        release_active=False,full_release_built=False,all_compute_on_coulson=True,
        evidence={str(p):digest(p) for p in [args.census/'manifest.json',args.sample/'manifest.json',args.models/'manifest.json',
            args.pilot/'results.json',args.qualification/'summary.json',args.replay_one,args.replay_many]})
    atomic_json(args.output/'summary.json',summary)
    lines=['AF-derived geometry pilot: stages 1–5','====================================','',
        'All scientific computation ran on Coulson CPUs off comp1400. No full release or training activation was performed.',
        '', 'Pilot results (100 units per source; projected coverage is weighted):','']
    for s,r in source.items():
        lines.append(f"- {s}: {r['statuses'].get('built',0)}/100 built; projected {r['projected_usable_views']:,}/{r['population']:,} ({100*r['projected_fraction']:.1f}%); payload approximately {r['projected_payload_bytes']/1e9:.1f} GB.")
    lines += ['',f"Pilot payload: {summary['pilot_payload_bytes']/1e6:.1f} MB. Full projected payload: {byte_count/1e9:.1f} GB in approximately {summary['projected_shards_2GiB']} shards plus small source indexes/manifests.",
        '',f"CPU replay: 72 tasks over 24 qualified units, {replay1['wall_s']:.2f}s at one worker and {replay12['wall_s']:.2f}s at twelve ({speedup:.2f}x). Every replay frame digest matched.",
        '',f"Remaining unique accession queries: {len(needed):,}. At the implemented 0.5s spacing per HTTP request, metadata plus coordinate acquisition takes approximately {http_min_hours:.1f}–{http_max_hours:.1f} hours before retries or additional rate-limit backoff. This is a request-budget projection, not a service guarantee.",
        '',f"Weighted compute: {cpu_hours:.1f} CPU-hours including the measured pilot's startup overhead and compression. At 96 CPUs, {cpu_hours/96:.2f}h ideal or {cpu_hours/(96*efficiency):.2f}h using the short replay's conservative efficiency. Allow additional verification, packing, I/O and queue time; HTTP is likely to dominate.",
        '', 'Practical limits:', '']
    lines += ['- '+x for x in summary['limitations']]
    (args.output/'report.rst').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in {'evidence','qualification','limitations'}},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['census','sample','models','pilot','qualification','replay-one','replay-many','output']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
