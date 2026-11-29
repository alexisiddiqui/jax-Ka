"""Verify pilot frames through actual loaders and write inactive source routes."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from pkabench.runtime import atomic_json, digest, require_compute
from pkatrain.augmentation_store import AugmentationStore
from pkatrain.production_alt import ReleaseSideStore
from pkatrain.production_loading import source_from_manifest
from pkatrain.loading import BucketPolicy, LoaderConfig


def read(path):return json.loads(Path(path).read_text())


def equal(left,right):
    if isinstance(left,dict):return all(k in right and equal(v,right[k]) for k,v in left.items())
    if isinstance(left,(list,tuple)):return len(left)==len(right) and all(equal(a,b) for a,b in zip(left,right))
    if isinstance(left,np.ndarray):return np.array_equal(left,right,equal_nan=True) if left.dtype.kind in 'fc' else np.array_equal(left,right)
    return left==right


def run(args):
    require_compute(threads=2)
    args.output.mkdir(parents=True,exist_ok=False)
    sample={r['unit_id']:r for r in pq.read_table(args.sample/'units.parquet').to_pylist()}
    results=read(args.pilot/'results.json'); result_by_id={r['unit_id']:r for r in results}
    memberships=pq.read_table(args.native_root/'pools-v2/membership.parquet').to_pylist()
    unit_roles={r['unit_id']:r['operational_role'] for r in memberships}
    membership_sha=digest(args.native_root/'pools-v2/membership.parquet')
    checks=[];source_reports={};cross_role={}
    for source in ['pinder','sabdab','pkpdb']:
        original=read(args.native_root/'candidate-manifests-v2'/(source+'.json'))
        original_rows={r['id']:r for r in original['records']}
        path=args.pilot/'views'/source
        with AugmentationStore(path) as store:
            store.verify_files()
            routes={};alternate_sizes={}
            for indexed in store.rows:
                uid=indexed['id'];frame=store.raw(uid);meta=frame['metadata'];row=sample[uid]
                if meta['source']!=source or meta['native_context_sha256']!=row['native_context_sha256'] or meta['membership_sha256']!=membership_sha:
                    raise ValueError('Prediction provenance differs from frozen membership')
                if not meta['donor_artifacts']:raise ValueError('Stored view has no prediction donor')
                if source=='pkpdb' and row['stratum']=='published_abag_component':
                    if {d['chain'] for d in meta['donor_artifacts']}!={c['chain'] for c in row['chains']}:
                        raise ValueError('Unresolved antibody-role assembly cannot use a partial chain substitution')
                for donor in meta['donor_artifacts']:
                    key=donor['donor_id']+':'+donor['model_sha256']
                    cross_role.setdefault(key,set()).add(row['operational_role'])
                routes[row['id']]=dict(recipient_unit_id=uid,recipient_context_sha256=row['native_context_sha256'],
                    donor_kind='prediction',prediction_policy='recipient-native-scope-v1',frame_sha256=indexed['sha256'],
                    donor_artifacts=meta['donor_artifacts'],membership_sha256=membership_sha,
                    mapping_receipt_sha256=meta['mapping_receipt_sha256'])
                arrays=frame['arrays']
                if any(k in arrays for k in ['labels','targets','train_mask','eval_mask']):raise ValueError('Prediction contains teacher supervision')
                if not np.isfinite(arrays['backbone']).all():raise ValueError('Invalid prediction backbone')
                alternate_sizes[row['id']]=dict(k=arrays['neighbors'].shape[1],sk=arrays['site_neighbors'].shape[1])
        native_path=args.pilot/'native'/source/'store-v2'
        native_records=read(native_path/'records.json')
        records=[];capacity_rows=[];extensions=0
        for native in native_records:
            cid=native['id'];row=copy.deepcopy(original_rows[cid]);uid=source+':'+cid
            for key in ['n','q','s']:
                if native[key]!=row[key]:raise ValueError('Rebuilt native scope/query dimensions differ: '+uid+':'+key)
            row.update({k:native[k] for k in ['n','k','q','s','sk','w_burial_mean','w_interface_mean']})
            if row['native_coordinate_sha256']!=sample[uid]['native_context_sha256']:raise ValueError('Current native route differs from census')
            records.append(row);capacities=dict(row)
            for k,v in alternate_sizes.get(cid,{}).items():capacities[k]=max(capacities[k],v)
            policy=BucketPolicy.from_json(original['bucket_policy'])
            oldcap=original['capacities'][policy.bucket(row['n'])]
            if cid in alternate_sizes:extensions+=int(alternate_sizes[cid]['k']>oldcap[1] or alternate_sizes[cid]['sk']>oldcap[4])
            capacity_rows.append(capacities)
        manifest=copy.deepcopy(original)
        manifest.update(store=str(native_path),store_verification_sha256=digest(native_path/'verification.json'),
            legacy_store_metadata_sha256=digest(native_path/'metadata.json'),records=records,
            capacities=policy.capacities(capacity_rows),release_active=False,pilot_only=True)
        manifest.pop('record_overrides',None)
        manifest['augmentation_role_policy']=dict(schema_version=2,membership_sha256=membership_sha,
            records={str(path):routes},unit_roles=unit_roles,prediction_policy='recipient-native-scope-v1')
        atomic_json(args.output/(source+'.json'),manifest)
        native=source_from_manifest(manifest,config=LoaderConfig(workers=1))
        off=source_from_manifest(manifest,config=LoaderConfig(workers=1),alternate=dict(store=str(path),probability=0))
        enabled=source_from_manifest(manifest,config=LoaderConfig(workers=1),alternate=dict(store=str(path),probability=1))
        used=0;load_times=[]
        try:
            for row in records:
                cid=row['id'];t=time.monotonic();baseline=native.load([cid]);load_times.append(time.monotonic()-t)
                disabled=off.load([cid])
                if not equal(baseline,disabled):raise ValueError('Disabled augmentation changes native batch: '+cid)
                if source=='pkpdb':
                    # Configuring views alone must never relabel or alter the
                    # ordinary pKPDB supervised path.
                    if not equal(baseline,enabled.load([cid])):raise ValueError('Site-only native supervision changed')
                    a,b,status=enabled.geometry_views([cid])[0]
                    if cid in routes:
                        if not status['used']:raise ValueError('Qualified site-only view fell back: '+str(status))
                        used+=1
                else:
                    alternate=enabled.load([cid]);selected=bool(alternate[0]['use_alt'][0].any())
                    if selected!=(cid in routes):raise ValueError('Prediction routing differs from qualified inventory')
                    for i in range(1,len(baseline)):
                        if not equal(baseline[i],alternate[i]):raise ValueError('Native targets/masks/metadata changed')
                    used+=int(selected)
                checks.append(dict(unit_id=source+':'+cid,status='passed',alternate=cid in routes))
            # A bad receipt must fail closed through the real loader.
            if routes:
                cid=next(iter(routes));routes[cid]['frame_sha256']='deliberately_invalid_canary'
                if source=='pkpdb':
                    if enabled.geometry_views([cid])[0][2]['used']:raise ValueError('Bad receipt did not fall back')
                elif enabled.load([cid])[0]['use_alt'].any():raise ValueError('Bad receipt did not fall back')
        finally:
            for loader in [native,off,enabled]:
                if loader.alt is not None:
                    for store,_,_ in loader.alt.entries:store.close()
                loader.close()
        source_reports[source]=dict(native_controls=len(records),qualified_views=used,
            production_capacity_extensions_required=extensions,loader_native_median_s=float(np.median(load_times)),
            manifest_sha256=digest(args.output/(source+'.json')))
    atomic_json(args.output/'checks.json',checks)
    atomic_json(args.output/'summary.json',dict(status='af_pilot_loaders_qualified',datasets=source_reports,
        checks=len(checks),shared_prediction_artifacts_across_roles=sum(len(v)>1 for v in cross_role.values()),
        split_authority='unchanged frozen v7 native recipients; AF artifacts have no invented experimental roles',
        release_active=False,full_release_built=False,training_objective_changed=False))
    print(json.dumps(read(args.output/'summary.json'),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['sample','pilot','native-root','output']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
