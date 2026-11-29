"""Freeze current v7 pKPDB views and qualify a complete-assembly increment."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pkabench.runtime import require_compute, atomic_json, digest, config_hash
from pkatrain.augmentation_store import AugmentationStore, ReleaseWriter
from pkatrain.masif_store import MaSIFStore
from masif_annotation_pilot import export_native
from masif_cache_audit import inspect_arrays
from masif_surface_quality import SURFACE_POLICY


POLICY='pkpdb-v7-native-surface-v1'
read=lambda p:json.loads(Path(p).read_text())


def write_inventory(path,units,pins):
    atomic_json(path,dict(format=POLICY,units=sorted(units,key=lambda u:u['id']),source_pins=pins,
        source='current v7 pKPDB native model context; no source-role substitution',release_active=False))


def load_inventory(path,split='all'):
    data=read(path)
    if data.get('format')!=POLICY:raise ValueError('Unknown v7 pKPDB surface inventory')
    for source,expected in data['source_pins'].items():
        if digest(source)!=expected:raise ValueError('Frozen v7 inventory input changed: '+source)
    seen=set()
    for item in data['units']:
        if (item['dataset']!='pkpdb' or item['unit_policy']!=POLICY or item['id'] in seen or
                item['unit_id']!='pkpdb:'+item['cid'] or item['split'] not in ('train','val')):
            raise ValueError('Invalid v7 pKPDB surface identity or membership')
        ids=item['canonical_residue_ids'];indices=item['chain_indices']
        if (not ids or ids!=sorted(set(ids)) or len(ids)!=item['n'] or
                not indices or len(indices)!=len(set(indices)) or
                any(type(i)!=int or not 0<=i<item['expected_chains'] for i in indices) or
                len(indices)!=len(item['source_chain_labels'])):
            raise ValueError('Invalid v7 pKPDB canonical physical-chain selection')
        if set(item['source_files_sha256'])!={'structure','defects.json','receipt.json'}:
            raise ValueError('Missing current native source pins')
        seen.add(item['id'])
    return [u for u in data['units'] if split=='all' or u['split']==split],dict(
        inventory_sha256=digest(path),unit_policy=POLICY,source=data['source'])


def init_preflight(runtime):
    global RUNTIME
    RUNTIME=Path(runtime)
    import pkatrain.production_sidechains as side
    import pkatrain.production_inputs as inputs
    side._pkpdb_atoms=lru_cache(maxsize=1)(side._pkpdb_atoms)
    inputs._residues=lru_cache(maxsize=1)(inputs._residues)


@lru_cache(maxsize=32)
def ccd_heavy(name):
    from biotite.structure.info import residue
    atoms=residue(name)
    return set(atoms.atom_name[~np.isin(atoms.element,['H','D'])])-{'OXT'}


def preflight(task):
    item,native=task;result=dict(id=item['id'],status='export_verified')
    try:
        for pin in native['input_pins']:
            if digest(pin['path'])!=pin['sha256']:raise ValueError('Current native input pin changed')
        with tempfile.TemporaryDirectory(prefix='pkpdb-v7-export-',dir='/tmp') as directory:
            path=Path(directory)/'input.pdb'
            info=export_native(RUNTIME,item,path,surface_policy=SURFACE_POLICY)
            from masif_native_recovery import pdb_atoms
            atoms,_=pdb_atoms(path.read_text());residues=defaultdict(set)
            for chain,number,name,atom in atoms:residues[chain,number,name].add(atom)
            missing=sum(len(ccd_heavy(key[2])-names) for key,names in residues.items())
            result.update(native_export_sha256=info['pdb_sha256'],missing_CCD_heavy_atoms=missing,
                source_heavy_atoms=info['heavy_atoms'])
    except (ValueError,KeyError,RuntimeError,OSError) as error:
        result.update(status='export_failed',error=str(error))
    return result


def prepare(args):
    require_compute(threads=args.workers*4)
    root=args.root;root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():raise FileExistsError('Immutable build plan exists')
    tasks=[r for r in pq.read_table(args.work/'remaining-native-surfaces.parquet').to_pylist() if r['source']=='pkpdb']
    members={r['unit_id']:r for r in pq.read_table(args.members).to_pylist() if r['source']=='pkpdb'}
    wanted={r['unit_id'] for r in tasks}
    native={r['unit_id']:r for r in pq.read_table(args.native).to_pylist() if r['unit_id'] in wanted}
    units=[]
    for task in tasks:
        context=native[task['unit_id']];member=members[task['unit_id']]
        definitions=next(p for p in context['input_pins'] if Path(p['path']).name=='defects.json')
        if digest(definitions['path'])!=definitions['sha256']:raise ValueError('Native physical-chain definitions changed')
        labels=read(definitions['path'])['sequences'];index={r['chain']:i for i,r in enumerate(labels)}
        selected=[];position=0;expected=[]
        ids=set(task['canonical_residue_ids'])
        for chain in context['chains']:
            chain_ids=set(range(position,position+chain['residues']));position+=chain['residues']
            if chain_ids & ids:
                if not chain_ids<=ids:raise ValueError('Required surface truncates a physical model chain')
                selected.append(chain['chain_id']);expected.extend(sorted(chain_ids))
        if expected!=task['canonical_residue_ids']:raise ValueError('Required physical chain scope differs')
        pins={Path(p['path']).name:p['sha256'] for p in context['input_pins']}
        structure=next(p for p in context['input_pins'] if p['path'].endswith('.cif.gz'))
        role='Ab' if 'antibody_only' in task['biological_scope'] else task['biological_scope'].removeprefix('joint_')
        if role not in ('Ab','Ag'):role='protein'
        units.append(dict(id=task['surface_id'],unit_id=task['unit_id'],dataset='pkpdb',cid=task['id'],state=task['state'],
            role=role,split='train' if member['operational_role']=='train' else 'val',group=member['group'],
            native_source_split=member['native_source_split'],family='pkpdb_'+role,n=task['n_res'],
            canonical_residue_ids=task['canonical_residue_ids'],chain_indices=[index[c] for c in selected],
            source_chain_labels=selected,expected_chains=len(labels),unit_policy=POLICY,
            native_coordinate_sha256=context['prepared_student_context_sha256'],
            source_files_sha256={'structure':structure['sha256'],'defects.json':pins['defects.json'],'receipt.json':pins['receipt.json']},
            assembly_scope=task['biological_scope']))
    pins={str(p):digest(p) for p in [args.work/'work-plan.json',args.work/'remaining-native-surfaces.parquet',
        args.work/'qualified-reuse-plan.parquet',args.members,args.native]}
    results=[]
    with ProcessPoolExecutor(args.workers,initializer=init_preflight,initargs=(args.runtime,)) as pool:
        for row in pool.map(preflight,[(u,native[u['unit_id']]) for u in units],chunksize=8):results.append(row)
    atomic_json(root/'preflight.json',dict(results=results,counts=dict(Counter(r['status'] for r in results))))
    good={r['id'] for r in results if r['status']=='export_verified' and r['missing_CCD_heavy_atoms']==0}
    for unit in units:
        proof=next(r for r in results if r['id']==unit['id'])
        unit['preflight']=proof
    selected=set()
    by_parent=defaultdict(list)
    for unit in units:by_parent[unit['unit_id']].append(unit)
    good_parents={uid for uid,rows in by_parent.items() if len(rows)<=8 and all(u['id'] in good for u in rows)}
    for split in ['train','val']:
        rows=sorted([u for u in units if u['unit_id'] in good_parents and u['split']==split],key=lambda u:u['n'])
        if not rows:raise ValueError('No chemically complete canary inputs in required split')
        for index in np.linspace(0,len(rows)-1,min(8,len(rows)),dtype=int):selected.add(rows[int(index)]['id'])
    for role in ['Ab','Ag']:
        rows=[u for u in units if u['unit_id'] in good_parents and u['role']==role]
        if rows:selected.add(max(rows,key=lambda u:u['n'])['id'])
    canary_parents={u['unit_id'] for u in units if u['id'] in selected}
    selected={u['id'] for u in units if u['unit_id'] in canary_parents}
    canary=[u for u in units if u['id'] in selected];remaining=[u for u in units if u['id'] not in selected]
    shards={k:[] for k in ['amd651','general601','general602','general603','general606']}
    weights={'amd651':20.,'general601':2.4,'general602':2.4,'general603':2.4,'general606':2.4};cost=Counter()
    for unit in sorted(remaining,key=lambda u:u['n']**1.5,reverse=True):
        target=min(shards,key=lambda k:cost[k]/weights[k]);shards[target].append(unit);cost[target]+=unit['n']**1.5
    write_inventory(root/'inventory.json',units,pins);write_inventory(root/'canary.json',canary,pins)
    for name,rows in shards.items():write_inventory(root/(name+'.json'),rows,pins)
    parents=[r for r in pq.read_table(args.work.parent/'masif-v7-coverage-audit-v1/assemblies.parquet').to_pylist()
        if r['unit_id'] in wanted]
    requirements=[r for r in pq.read_table(args.work.parent/'masif-v7-coverage-audit-v1/surfaces.parquet').to_pylist()
        if r['unit_id'] in wanted]
    atomic_json(root/'assembly-requirements.json',dict(parents=parents,surfaces=requirements))
    scientific=read(args.profile)['provenance']
    atomic_json(root/'plan.json',dict(status='frozen',fresh_surfaces=len(units),assemblies=len(wanted),
        canary_surfaces=len(canary),shard_counts={k:len(v) for k,v in shards.items()},source_pins=pins,
        inventory_sha256=digest(root/'inventory.json'),canary_sha256=digest(root/'canary.json'),
        shard_pins={k:digest(root/(k+'.json')) for k in shards},
        requirements_sha256=digest(root/'assembly-requirements.json'),qualified_reuse_plan=str(args.work/'qualified-reuse-plan.parquet'),
        scientific_profile={k:scientific[k] for k in ['checkpoint_sha256','paper_runtime_sha256','preprocessing_profile']},
        GPU_cap=2,comp1400_CPU_cap=16,preparation_on_comp1400=False,release_active=False))
    load_inventory(root/'inventory.json')
    print(json.dumps(read(root/'plan.json'),indent=2),flush=True)


def check_record(item,record,profile,reused=False):
    meta,arrays=record['metadata'],record['arrays'];receipt=meta['receipt']
    if meta['dataset']!='pkpdb' or meta['cid']!=item['cid']:raise ValueError('Native surface identity differs')
    if any(receipt.get(k)!=v for k,v in profile.items()):raise ValueError('Surface scientific profile differs')
    if arrays['canonical_residue_ids'].tolist()!=item['canonical_residue_ids']:raise ValueError('Surface canonical selection differs')
    for attempt in receipt.get('msms_atom_order_recovery',[]):
        transform=attempt.get('rigid_sampling_transform')
        if transform is None:continue
        rotation=np.asarray(transform['rotation']);center=np.asarray(transform['center'])
        error=transform['native_roundtrip_max_error_A']
        if (rotation.shape!=(3,3) or center.shape!=(3,) or not np.isfinite(rotation).all() or
                not np.isfinite(center).all() or not np.isfinite(error) or error>1e-7 or
                not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-12,rtol=0) or
                not np.isclose(np.linalg.det(rotation),1.,atol=1e-12,rtol=0)):
            raise ValueError('Invalid coordinate-preserving MSMS recovery transform')
    hard,review,metrics=inspect_arrays(arrays)
    if hard or not (np.linalg.norm(arrays['descriptors'],axis=1)>1e-6).all():raise ValueError('Invalid native surface arrays: '+repr(hard))
    if not reused:
        if any(meta.get(k)!=item[k] for k in ['id','state','split','group','chain_indices','source_chain_labels']):
            raise ValueError('Current v7 surface scope/role differs')
        if (receipt.get('surface_policy')!=SURFACE_POLICY or receipt.get('reference_patches_checked')!=3 or
                receipt.get('descriptor_max_reference_error',1)>1e-4):raise ValueError('Current preparation or GPU-reference check differs')
        if item['preflight']['status']=='export_verified' and meta['source']['pdb_sha256']!=item['preflight']['native_export_sha256']:
            raise ValueError('Native export changed after preflight')
    return dict(id=item['id'],review_flags=review,metrics=metrics)


def canary_build_path(root):
    """Use a pinned retry overlay; retain the original failed canary evidence."""
    original=root/'build/canary';marker=root/'canary-build-override.json'
    if not marker.exists():return original
    overlay=read(marker);path=Path(overlay['path'])
    if not path.resolve().is_relative_to(root.resolve()):raise ValueError('Canary overlay escapes build root')
    checks=[(original/'report.json',overlay['original_report_sha256']),
        (path/'report.json',overlay['report_sha256']),(path/'fingerprints/manifest.json',overlay['manifest_sha256'])]
    if any(digest(p)!=expected for p,expected in checks):raise ValueError('Canary recovery evidence changed')
    return path


def qualify_canary(args):
    require_compute(threads=4)
    plan=read(args.root/'plan.json');items,_=load_inventory(args.root/'canary.json')
    if digest(args.root/'canary.json')!=plan['canary_sha256']:raise ValueError('Canary inventory changed')
    path=canary_build_path(args.root)
    report=read(path/'report.json')
    failed={r['id']:r for r in report['parents'] if r['status']!='complete'}
    held_parents=set()
    if failed:
        hold_path=args.root/'canary-approved-holds.json'
        if not hold_path.exists():raise ValueError('Canary failures require diagnosis before bulk submission')
        approved=read(hold_path)
        if (approved['source_report_sha256']!=digest(path/'report.json') or
                approved['inventory_sha256']!=digest(args.root/'canary.json') or
                set(approved['holds'])!=set(failed)):
            raise ValueError('Canary hold evidence does not match the actual source failures')
        from masif_v7_pkpdb_qualify import source_failure
        lookup={u['id']:u for u in items}
        for rid,row in failed.items():
            if source_failure(row) is None or source_failure(row)!=approved['holds'][rid]['reason']:
                raise ValueError('Unexpected canary failures cannot be feature-held')
            held_parents.add(lookup[rid]['unit_id'])
    with AugmentationStore(path/'fingerprints') as store:
        successful=[u for u in items if u['id'] not in failed]
        if set(store.by_id)!={u['id'] for u in successful}:raise ValueError('Canary coverage differs')
        checks=[check_record(u,store.raw(u['id']),plan['scientific_profile']) for u in successful]
        mapping={u['id']:store.raw(u['id'])['arrays']['canonical_residue_ids'].tolist() for u in successful}
    reuse=pq.read_table(plan['qualified_reuse_plan']).to_pylist()
    requirements=read(args.root/'assembly-requirements.json')
    admitted=[u for u in items if u['unit_id'] not in held_parents]
    if failed and (len(admitted)<8 or {u['split'] for u in admitted}!={'train','val'}):
        raise ValueError('Insufficient healthy whole-assembly canary coverage')
    parents={u['unit_id'] for u in admitted};parent_checks=[]
    for uid in parents:
        specs=[s for s in requirements['surfaces'] if s['unit_id']==uid]
        seen=set()
        for spec in specs:
            ids=mapping.get(spec['surface_id'])
            if ids is None:
                reference=next(r for r in reuse if r['surface_id']==spec['surface_id'])
                with AugmentationStore(reference['source_store']) as source:
                    if source.by_id[reference['original_surface_id']]['sha256']!=reference['source_frame_sha256']:
                        raise ValueError('Qualified canary reuse frame changed')
                    ids=source.raw(reference['original_surface_id'])['arrays']['canonical_residue_ids'].tolist()
            if ids!=spec['canonical_residue_ids'] or seen & set(ids):raise ValueError('Canary partner partition differs')
            seen.update(ids)
        parent=next(p for p in requirements['parents'] if p['unit_id']==uid)
        if seen!=set(range(parent['canonical_residues'])):raise ValueError('Canary assembly is incomplete')
        parent_checks.append(dict(unit_id=uid,surfaces=len(specs),canonical_residues=len(seen)))
    atomic_json(args.root/'canary-qualification.json',dict(status='passed_with_explicit_holds' if failed else 'passed',
        surfaces=len(successful),requested_surfaces=len(items),held_surfaces=len(failed),held_assemblies=sorted(held_parents),checks=checks,
        complete_assemblies=parent_checks,inventory_sha256=digest(args.root/'canary.json'),
        hold_evidence_sha256=digest(hold_path) if failed else None,release_active=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','canary'])
    p.add_argument('--root',type=Path,required=True)
    for name in ['work','members','native','runtime','profile']:p.add_argument('--'+name,type=Path)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if args.command=='prepare':prepare(args)
    else:qualify_canary(args)
