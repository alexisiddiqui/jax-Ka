"""Qualify complete v7 pKPDB increments and preserve explicit feature holds."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import json
import time

import numpy as np
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter
from pkatrain.masif_store import MaSIFStore
from masif_v7_pkpdb_build import read,load_inventory,check_record,canary_build_path


def source_failure(row):
    """Only named preparation/numerical failures can become feature holds."""
    error=row.get('error','');lower=error.lower();stage=row.get('stage')
    if any(word in lower for word in ['gpu','cuda','spool','permission denied','out of memory','no space left','response timed out','pin changed','input changed']):
        return None
    if 'repair limit is set at 10%' in error:return 'source_exceeds_existing_parse_repair_limit'
    if stage=='surface' and error.startswith('KeyError:') and row.get('preflight',{}).get('missing_CCD_heavy_atoms',0)>0:
        return 'source_missing_hydrogen_bond_reference_atoms'
    if stage=='surface' and any(word in lower for word in ['msms','read_msms','compute_msms']):
        return 'native_meshing_failed'
    if stage=='mesh_quality' and any(word in lower for word in ['mesh','component','normals']):
        return 'native_mesh_quality_failed'
    if stage=='paper_matlab' and 'cross' in lower:return 'original_paper_patch_geometry_failed'
    if (stage=='source_export' and row.get('preflight',{}).get('status')=='export_failed' and
            any(word in lower for word in ['terminal oxygen','c-terminal geometry'])):
        return 'native_export_preparation_failed'
    return None


def qualify(root):
    require_compute(threads=4)
    began=time.monotonic();root=Path(root);plan=read(root/'plan.json')
    report_path=root/'qualification.json'
    stores=[]
    try:
        if digest(root/'inventory.json')!=plan['inventory_sha256']:raise ValueError('Frozen inventory changed')
        if digest(root/'assembly-requirements.json')!=plan['requirements_sha256']:raise ValueError('Frozen assembly requirements changed')
        items,_=load_inventory(root/'inventory.json');lookup={u['id']:u for u in items}
        successful={};failed={};worker_ids=set();source_manifests={}
        for name in ['canary',*plan['shard_counts']]:
            if name!='canary' and not plan['shard_counts'][name]:continue
            inventory_path=root/(name+'.json')
            expected_sha=plan['canary_sha256'] if name=='canary' else plan['shard_pins'][name]
            if digest(inventory_path)!=expected_sha:raise ValueError('Frozen shard inventory changed')
            requested={r['id'] for r in read(inventory_path)['units']}
            path=canary_build_path(root) if name=='canary' else root/'build'/name
            report=read(path/'report.json')
            outcomes={r['id']:r for r in report['parents']}
            if set(outcomes)!=requested or worker_ids&requested:raise ValueError('Build outcomes are incomplete or overlapping')
            worker_ids.update(requested)
            store=AugmentationStore(path/'fingerprints');stores.append(store)
            source_manifests[str(path/'fingerprints')]=digest(path/'fingerprints/manifest.json')
            complete={rid for rid,r in outcomes.items() if r['status']=='complete'}
            if set(store.by_id)!=complete:raise ValueError('Build output differs from its outcomes')
            successful.update({rid:store for rid in complete})
            failed.update({rid:r for rid,r in outcomes.items() if r['status']!='complete'})
        if worker_ids!=set(lookup):raise ValueError('Some requested fresh surfaces were never attempted')
        holds=defaultdict(list);unresolved=[]
        for rid,row in failed.items():
            reason=source_failure(row)
            if reason is None:unresolved.append(dict(id=rid,stage=row.get('stage'),error=row.get('error')))
            else:holds[lookup[rid]['unit_id']].append(dict(id=rid,reason=reason,detail=row['error']))
        atomic_json(root/'failure-diagnostics.json',dict(feature_holds=dict(holds),unresolved=unresolved))
        if unresolved:raise ValueError('Unexpected infrastructure/resource failures need diagnosis before publication')
        requirements=read(root/'assembly-requirements.json');parents={p['unit_id']:p for p in requirements['parents']}
        specs=defaultdict(list)
        for s in requirements['surfaces']:specs[s['unit_id']].append(s)
        import pyarrow.parquet as pq
        references={r['surface_id']:r for r in pq.read_table(plan['qualified_reuse_plan']).to_pylist()}
        @lru_cache(maxsize=16)
        def reuse_store(path):
            store=AugmentationStore(path);stores.append(store);return store
        target=root/'release'
        if target.exists():raise FileExistsError('Immutable increment release exists')
        output=root/('.release-pending-'+str(__import__('os').getpid()))
        profile=plan['scientific_profile'];checks=[];coverage=[];raw_hashes={};selected_ids=[]
        provenance=dict(kind='pkpdb-v7-native-complete-assembly-increment-v1',source_manifests=source_manifests,
            source_inventory_sha256=plan['inventory_sha256'],qualified_reuse_plan_sha256=digest(plan['qualified_reuse_plan']),
            preparation_policy='explicit per-frame original profile; no tensor recalculation on reuse',
            release_active=False,**profile)
        with ReleaseWriter(output,provenance,zstd_level=1,shard_bytes=2*1024**3) as writer:
            for uid,parent in sorted(parents.items()):
                split='train' if parent['operational_role']=='train' else 'val'
                required=[];seen=set()
                for spec in specs[uid]:
                    scope=spec['biological_scope'];role=scope.removeprefix('joint_')
                    if 'antibody_only' in scope:role='Ab'
                    if role not in ('Ab','Ag'):role='protein'
                    required.append(dict(id=spec['surface_id'],state=spec['state'],role=role))
                coverage.append(dict(dataset='pkpdb',cid=parent['id'],split=split,group=parent['group'],
                    canonical_residues=parent['canonical_residues'],status='held' if uid in holds else 'covered',
                    reasons=[r['reason'] for r in holds.get(uid,[])],required_units=required,
                    native_coordinate_sha256=next(s['native_context_sha256'] for s in specs[uid])))
                if uid in holds:continue
                for spec,requirement in zip(specs[uid],required):
                    rid=spec['surface_id'];reused=rid in references
                    item=dict(spec,id=rid,dataset='pkpdb',cid=parent['id'],split=split,group=parent['group'])
                    if reused:
                        reference=references[rid];store=reuse_store(reference['source_store'])
                        if digest(Path(reference['source_store'])/'manifest.json')!=reference['source_manifest_sha256']:
                            raise ValueError('Qualified reuse source manifest changed')
                        if store.by_id[reference['original_surface_id']]['sha256']!=reference['source_frame_sha256']:
                            raise ValueError('Qualified reuse source frame changed')
                        record=store.raw(reference['original_surface_id'])
                        if record['metadata']['source']['pdb_sha256']!=reference['native_export_sha256']:
                            raise ValueError('Qualified reuse preparation evidence differs')
                    else:
                        item=lookup[rid];record=successful[rid].raw(rid)
                    checks.append(check_record(item,record,profile,reused=reused))
                    arrays=record['arrays'];ids=arrays['canonical_residue_ids'].tolist()
                    if seen&set(ids):raise ValueError('Increment has overlapping canonical surfaces')
                    seen.update(ids)
                    meta=dict(record['metadata']);meta.update(id=rid,split=split,group=parent['group'],role=requirement['role'])
                    if reused:
                        meta['v7_reuse_reference']=dict(reference,original_id=record['metadata'].get('id'),
                            original_split=record['metadata']['split'],original_group=record['metadata'].get('group'),
                            original_group_recorded='group' in record['metadata'])
                    summary=dict(item,role=requirement['role'],surface_policy=meta['receipt'].get('surface_policy','original-v1'))
                    writer.add(rid,meta,arrays,summary=summary);selected_ids.append(rid)
                    raw_hashes[rid]={k:__import__('hashlib').sha256(a.tobytes()).hexdigest() for k,a in arrays.items()}
                if seen!=set(range(parent['canonical_residues'])):raise ValueError('Increment does not cover complete native assembly')
            writer.finish(expected_ids=selected_ids)
        atomic_json(output/'coverage.json',dict(format='masif-native-assembly-coverage-v1',parents=coverage,
            source_inventory_sha256=plan['inventory_sha256'],release_active=False))
        atomic_json(output/'policy.json',dict(name='pkpdb-v7-native-increment-explicit-profiles-v1',
            incomplete_assembly='held; neither orphan partner nor fabricated values exposed',release_active=False))
        manifest=read(output/'manifest.json')
        for name in ['coverage.json','policy.json']:manifest['files'][name]=digest(output/name)
        manifest['provenance'].update(covered_assemblies=sum(p['status']=='covered' for p in coverage),held_assemblies=len(holds))
        atomic_json(output/'manifest.json',manifest)
        with MaSIFStore(output) as reader:
            for parent in coverage:
                if parent['status']=='held':
                    try:reader.load_assembly('pkpdb',parent['cid'],split=parent['split'])
                    except KeyError:continue
                    raise ValueError('Incomplete assembly was admitted')
                assembly=reader.load_assembly('pkpdb',parent['cid'],split=parent['split'])
                for unit in assembly['units']:
                    for key,a in unit['arrays'].items():
                        if __import__('hashlib').sha256(a.tobytes()).hexdigest()!=raw_hashes[unit['id']][key]:
                            raise ValueError('Feature tensors changed during metadata relinking')
        output.rename(target);output=target
        atomic_json(report_path,dict(status='passed_with_explicit_holds' if holds else 'passed',
            fresh_requested=len(items),fresh_successful=len(successful),fresh_failed=len(failed),
            covered_assemblies=sum(p['status']=='covered' for p in coverage),held_assemblies=len(holds),
            qualified_surfaces=len(selected_ids),reused_surfaces=sum(r in references for r in selected_ids),
            compressed_bytes=manifest['compressed_bytes'],reader_files=len(list(output.iterdir())),
            manifest_sha256=digest(output/'manifest.json'),checks=checks,feature_holds=dict(holds),
            tensors_preserved_on_metadata_relink=True,release_active=False,membership_modified=False,labels_modified=False,
            wall_s=time.monotonic()-began))
    except Exception as error:
        atomic_json(report_path,dict(status='requires_diagnosis',error=type(error).__name__+': '+str(error),release_active=False))
        raise
    finally:
        for store in stores:store.close()
        (root/'spool').mkdir(exist_ok=True);(root/'spool/stop').touch()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    qualify(p.parse_args().root)
