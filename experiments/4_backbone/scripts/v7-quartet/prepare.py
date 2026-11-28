"""Freeze this approved v7 recipe, chain guards and bounded pipeline requests."""
from pathlib import Path
from collections import Counter
import json
import pyarrow.parquet as pq
import numpy as np
from pkabench.runtime import atomic_json,digest,require_compute
from pkatrain import production_loading as pl,production_residue as pr
from pkatrain.loading import BucketPolicy

H=Path.home();R=H/'_runtime/sabdab-v7-native-training-v1';A=H/'fv-units-inbox/edge-spectral/v7-quartet';D=A/'finish'
require_compute(threads=2,allow_comp1400=True)
(D/'config').mkdir(exist_ok=True)
oldmeta={}
for name in ('pinder.tsv','pinder-val.tsv'):oldmeta.update(pr.chain_metadata(H/'_runtime/abdata-v6c/pool'/name))
members=pq.read_table(R/'pools-v2/membership.parquet').to_pylist();members={r['unit_id']:r for r in members}
sunits={r['unit_id']:r for r in pq.read_table(H/'_runtime/sabdab-v7-build-audit-v1/sabdab/units.parquet').to_pylist()}
roles=json.loads((A/'gate-role-audit-v2.json').read_text());diagnostics={role:[r['id'] for r in roles if r['role']==role] for role in ('validation','train','quarantine','pending')}
legacy=json.loads((R/'native-metadata/pinder/manifest-v1.json').read_text());legacy={r['id']:r for r in legacy['records']}
meta={};manifests={};counts={};sources={}
native_residues=pr.ResidueTable(H/'_runtime/abdata-v6c/runtime')
for s in ('pinder','pkpdb','sabdab'):
 m=json.loads((R/'candidate-manifests-v2'/f'{s}.json').read_text())
 m.pop('augmentation_role_policy',None); m.pop('pool',None);m.pop('pool_sha256',None)
 for r in m['records']:
  uid=s+':'+r['id'];r['operational_group']=members[uid]['group']
  if s=='pkpdb':continue
  if s=='pinder':
   # Catalogue chain concatenation can differ from graph-node order. Keep
   # the immutable native per-node partition, not a reconstructed ordering.
   native_row=native_residues.row(r['id'])
   r['residue_side']=pr.interaction_sides(native_row).astype(int).tolist()
  mem=members[uid];groups={mem['group'],*mem['source_groups']}
  if s=='pinder':
   code,side,g,uni=oldmeta[r['id']];groups.update(g if isinstance(g,frozenset) else [g])
  else:
   code,side=2,0
   # Source provides no UniProt assignment: retain unknown status explicitly.
   # Add exact-chain sequence guards, rather than fabricating UniProt IDs.
   uni=['seq:'+c['sequence_key'] for c in sunits[uid]['chains']]
  meta[uid]=dict(**{'class':code},side_a=side,groups=sorted(groups),guard_ids=list(uni),uniprot_status='not supplied; sequence and operational-group guards' if s=='sabdab' else 'legacy v6c metadata')
 if s=='pinder':
  existing={r['id'] for r in m['records']}
  for role,ids in diagnostics.items():
   for cid in ids:
    if cid not in existing:
     r=dict(legacy[cid],split='diagnostic',source='pinder',operational_role=role)
     m['records'].append(r);existing.add(cid)
    if 'pinder:'+cid not in meta:
     code,side,g,uni=oldmeta[cid]
     meta['pinder:'+cid]=dict(**{'class':code},side_a=side,groups=list(g) if isinstance(g,frozenset) else [g],guard_ids=list(uni))
  m['store']='${V7_PINDER_BASE}/store-v2'
  for patch in m.get('record_overrides',[]):patch['store']='${V7_COMMON}/pinder-patches/store-v2'
 elif s=='pkpdb':m['store']='${V7_PKPDB_BASE}/store-v2'
 else:m['store']='${V7_SABDAB}/graphs/store-v2'
 policy=BucketPolicy((256,512,768,1024,1536),(16,)*5)
 m['bucket_policy']=policy.to_json();m['capacities']=policy.capacities(m['records'])
 atomic_json(D/'config'/f'{s}.json',m);manifests[s]=m
 counts[s]=dict(train=len(pl.select(m,'train',.5)),validation=len(pl.select(m,'val')))
 sources[s]=dict(manifest=f'{s}.json',manifest_sha256=digest(D/'config'/f'{s}.json'))
 if s=='pinder':sources[s].update(aux_root='${V7_PINDER_AUX}',hotspot='${V7_PINDER_HOTSPOT}',extra_hotspot='${V7_EXTRA_HOTSPOT}')
 elif s=='pkpdb':sources[s]['aux_root']='${V7_PKPDB_AUX}'
 else:sources[s]['packed_aux']='${V7_SABDAB}/aux'
atomic_json(D/'config/chain-metadata.json',meta)
atomic_json(D/'config/legacy-diagnostics.json',diagnostics)
config=dict(schema=1,name='pool-v7-native-v1',fraction=.5,sources=sources,chain_metadata='chain-metadata.json',legacy_diagnostics='legacy-diagnostics.json',validation='regular v7 operational; published SAbDab test 573',legacy_policy='581 validation diagnostic; 123 train / 77 quarantine / 2 pending non-independent diagnostics; no training veto',counts=counts)
atomic_json(D/'config/pool-v7-native-v1.json',config)
# Eight small whole-Fv/native Ab/Ag examples, plus PINDER in the same bucket.
sab=sorted(pl.select(manifests['sabdab'],'train',.5),key=lambda r:(r['n'],r['id']))
policy=BucketPolicy((256,512,768,1024,1536),(16,)*5);bucket=policy.bucket(sab[7]['n'])
chosen=[]
for r in sab:
 uid='sabdab:'+r['id'];mm=meta[uid]
 as_tuple=lambda v:(v['class'],v['side_a'],frozenset(v['groups']),tuple(v['guard_ids']))
 if all(pr.chain_guard(as_tuple(mm),as_tuple(meta['sabdab:'+x['id']])) is None for x in chosen):chosen.append(r)
 if len(chosen)==8:break
assert len(chosen)==8
bucket=policy.bucket(chosen[-1]['n'])
# Keep one bucket while choosing eight independently crossable Ab/Ag units.
if any(policy.bucket(r['n'])!=bucket for r in chosen):
 candidates=[r for r in sab if policy.bucket(r['n'])==bucket];chosen=[]
 for r in candidates:
  if all(pr.chain_guard(as_tuple(meta['sabdab:'+r['id']]),as_tuple(meta['sabdab:'+x['id']])) is None for x in chosen):chosen.append(r)
  if len(chosen)==8:break
assert len(chosen)==8
sab=chosen
pinder=sorted([r for r in pl.select(manifests['pinder'],'train',.5) if policy.bucket(r['n'])==bucket],key=lambda r:r['n'])[:2]
pk=sorted(pl.select(manifests['pkpdb'],'train',.5),key=lambda r:r['n'])[:2]
smoke=dict(paired=['sabdab:'+r['id'] for r in sab]+['pinder:'+r['id'] for r in pinder],pkpdb=[r['id'] for r in pk])
atomic_json(D/'smoke-ids.json',smoke)
# Small pipeline proof, separate from full model evaluation.
score={s:[r['id'] for r in sorted(pl.select(manifests[s],'val'),key=lambda r:(r['n'],r['id']))[:4]] for s in manifests}
# Include all role columns and some Ab/Ag examples, so swap/wrong-antibody code executes.
for role,ids in diagnostics.items():
 chosen=sorted(ids,key=lambda c:legacy[c]['n'])[:2]
 score['diagnostic_'+role]=chosen
abag=[r['id'] for r in sorted(pl.select(manifests['pinder'],'val'),key=lambda r:r['n']) if meta['pinder:'+r['id']]['class']==2][:3]
score['pinder']=sorted(set(score['pinder']+abag))
val=sorted(pl.select(manifests['sabdab'],'val'),key=lambda r:r['n'])
fvs=[r for r in val if sum(c['side']=='A' for c in sunits['sabdab:'+r['id']]['chains'])>1]
chosen=[]
for r in fvs+val:
 if r['id'] not in [x['id'] for x in chosen] and all(pr.chain_guard(as_tuple(meta['sabdab:'+r['id']]),as_tuple(meta['sabdab:'+x['id']])) is None for x in chosen):chosen.append(r)
 if len(chosen)==4:break
score['sabdab']=[r['id'] for r in chosen]
atomic_json(D/'pipeline-ids.json',score)
requests=[]
for s in ('pinder','pkpdb'):
 ids=set(score[s])|set(smoke['pkpdb'] if s=='pkpdb' else [c.split(':',1)[1] for c in smoke['paired'] if c.startswith('pinder:')])
 if s=='pinder':ids.update(c for role in diagnostics for c in score['diagnostic_'+role])
 original=json.loads((R/'native-metadata'/s/'manifest-v1.json').read_text())
 requests.append(dict(dataset=s,ids=sorted(ids),store=original['store'],metadata_sha256=digest(R/'native-metadata'/s/'metadata.json'),verification_sha256=original['store_verification_sha256']))
atomic_json(D/'frame-requests.json',requests)
print(json.dumps(dict(counts=counts,smoke=smoke,requests=[dict(source=r['dataset'],records=len(r['ids'])) for r in requests]),indent=2))
