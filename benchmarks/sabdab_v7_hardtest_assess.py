import csv,gzip,hashlib,json,os,sqlite3,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from pkabench.runtime import require_compute,atomic_json,digest
require_compute(threads=8,allow_comp1400=True)
H=Path.home();R=H/'_runtime/sabdab-v7-hardtest-v1';CODE=H/'jax-Ka-v7-hardtest';sys.path.insert(0,str(CODE/'benchmarks'))
from sabdab_pool_overlap import compare
PROFILE=CODE/'config/hardtest-profile-v1.json';profile=json.loads(PROFILE.read_text());pin=digest(PROFILE)
rows=json.loads((R/'candidate-sequences.json').read_text());numbered=json.loads((R/'candidate-numbering.json').read_text())['numbered']
con=sqlite3.connect(R/'references.sqlite');refs=json.loads((R/'reference-inventory.json').read_text())
mm=H/'_runtime/jax-Ka/pkabench/audits/foldbench-full-v1/tools/mmseqs/bin/mmseqs'
# Explicit unrounded match counts and coordinate spans govern strict cutoffs.
cmd=[str(mm),'easy-search',str(R/'candidate-antigen.fasta'),str(R/'reference.fasta'),str(R/'antigen-hits.tsv'),str(R/'mmseqs-tmp'),'--min-seq-id','0.3','-c','0','-a','1','--alignment-mode','3','--seq-id-mode','0','--max-seqs','1000000','-s','7.5','-e','1000000','--exhaustive-search','1','--threads','8','--split-memory-limit','12G','--remove-tmp-files','1','--format-output','query,target,qaln,taln,qstart,qend,qlen,tstart,tend,tlen']
print('Antigen search',flush=True)
if (R/'candidate-antigen.fasta').stat().st_size and not os.environ.get('HARDTEST_REUSE_ANTIGEN_HITS'):
 with (R/'mmseqs.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
elif not (R/'candidate-antigen.fasta').stat().st_size:(R/'antigen-hits.tsv').write_text('')
maxag={};agproof={}
for line in (R/'antigen-hits.tsv').open():
 q,t,qaln,taln,qs,qe,ql,ts,te,tl=line.rstrip().split('\t');qs,qe,ql,ts,te,tl=map(int,[qs,qe,ql,ts,te,tl]);al=len(qaln);assert al==len(taln) and al>0;ni=sum(a==b and a!='-' for a,b in zip(qaln,taln));identity=ni/al;coverage=max((qe-qs+1)/ql,(te-ts+1)/tl)
 if coverage>=.5 and identity>maxag.get(q,-1):maxag[q]=identity;agproof[q]=dict(reference_sequence_key=t,identity=identity,coverage=coverage,nident=ni,alnlen=al,qstart=qs,qend=qe,qlen=ql,tstart=ts,tend=te,tlen=tl)
assert max(maxag.values(),default=0)>=.4, 'Positive-control antigen homology absent: inspect aligner export'
print('Antigen search complete',len(maxag),flush=True)
# Preserve actual reference pairing; no light chain can be borrowed across units.
units=defaultdict(lambda:dict(H={},L={}))
for uid,chain,key,typ,num in con.execute('select * from domains'):
 role='H' if typ=='H' else 'L';d={(int(p),str(i).strip()):a for p,i,a in json.loads(num) if a!='-'}
 if all(any(lo<=p<=hi for p,i in d) for lo,hi in [(27,38),(56,65),(105,117)]):units[uid][role][json.dumps(sorted([(p,i,a) for (p,i),a in d.items()]))]=d
heavy={};pairs={}
for uid,u in units.items():
 for hk,h in u['H'].items():
  heavy.setdefault(hk,(uid,h))
  if u['L']:
   # Several alternative annotations can belong to one verified unit. Evaluate
   # every within-unit alternative conservatively, never cross-unit pairing.
   for lk,l in u['L'].items():pairs.setdefault((hk,lk),(uid,h,l))
  else:pairs.setdefault((hk,''),(uid,h,{}))
heavy=list(heavy.values());pairs=list(pairs.values());qh=[];ql=[];good=[]
for r in rows:
 r['antigen_max_identity']=max([maxag.get(v['sequence_key'],0) for v in r.get('antigen_sequences',[])],default=None)
 r['antigen_evidence']=[dict(candidate_chain=v['chain'],**agproof[v['sequence_key']]) for v in r.get('antigen_sequences',[]) if v['sequence_key'] in agproof]
 if r['status']!='sequence_assessed':continue
 domains={};error=None
 for role,v in r['antibody_sequences'].items():
  ds=[d for d in numbered.get(v['sequence_key'],[]) if (d['chain_type']=='H')==(role=='H')]
  if len(ds)!=1:error='missing or ambiguous ANARCI '+role;break
  d={(int(p),str(i).strip()):a for p,i,a in ds[0]['numbering'] if a!='-'}
  if not all(any(lo<=p<=hi for p,i in d) for lo,hi in [(27,38),(56,65),(105,117)]):error='incomplete CDRs '+role;break
  domains[role]=d
 if error:r.update(status='unassessed',reason=error);continue
 r['kind']='antibody' if 'L' in domains else 'nanobody';r['status']='numbered';good.append(r);qh.append(domains['H']);ql.append(domains.get('L',{}))
print('CDR matrix',len(good),'queries',len(heavy),'heavy refs',len(pairs),'paired/unit refs',flush=True)
if good:
 hs=compare(qh,[h for uid,h in heavy]);psh=compare(qh,[h for uid,h,l in pairs]);psl=compare(ql,[l for uid,h,l in pairs])
 def sizes(d):return np.array([sum(lo<=p<=hi for p,i in d) for lo,hi in [(27,38),(56,65),(105,117)]])
 rh=np.array([sizes(h) for uid,h,l in pairs]);rl=np.array([sizes(l) for uid,h,l in pairs])
 for ix,r in enumerate(good):
  if r['kind']=='nanobody':scores=hs['cdrs'][ix];best=int(scores.argmax());cdr=float(np.rint(scores[best]*sum(max(sum(lo<=p<=hi for p,i in qh[ix]),sum(lo<=p<=hi for p,i in heavy[best][1])) for lo,hi in [(27,38),(56,65),(105,117)]))/sum(max(sum(lo<=p<=hi for p,i in qh[ix]),sum(lo<=p<=hi for p,i in heavy[best][1])) for lo,hi in [(27,38),(56,65),(105,117)]));ref=heavy[best][0]
  else:
   dh=np.maximum(sizes(qh[ix]),rh).sum(axis=1);dl=np.maximum(sizes(ql[ix]),rl).sum(axis=1)
   # Heavy-only reference antibodies use their available H loops.
   den=dh+dl;has_light=rl.sum(axis=1)>0
   den=np.where(has_light,den,dh)
   matches=np.rint(psh['cdrs'][ix]*dh)+np.where(has_light,np.rint(psl['cdrs'][ix]*dl),0)
   scores=matches/np.maximum(den,1);best=int(scores.argmax());cdr=float(scores[best]);ref=pairs[best][0]
  h3s=hs['cdr3'][ix];h3best=int(h3s.argmax());h3den=max(sum(105<=p<=117 for p,i in qh[ix]),sum(105<=p<=117 for p,i in heavy[h3best][1]));h3exact=float(np.rint(h3s[h3best]*h3den)/h3den);r.update(cdr_max_identity=cdr,cdr_reference=ref,cdrh3_max_identity=h3exact,cdrh3_reference=heavy[h3best][0])
  r['known_reference_rejection']=r['antigen_max_identity']>=.4 or cdr>=.7 or r['cdrh3_max_identity']>=.8
# A known violating hit certifies rejection even if another reference remains
# unassessed. Absence of a hit never certifies a missing reference as clean.
grid=[]
for ag in [.3,.4,.5]:
 for cd in [.6,.7,.8]:
  remaining=[r for r in good if r['antigen_max_identity']<ag and r['cdr_max_identity']<cd and r['cdrh3_max_identity']<.8]
  grid.append(dict(antigen_threshold=ag,cdr_threshold=cd,known_reference_screen_remaining=len(remaining),remaining_pdb_entries=len({r['pdb_id'] for r in remaining}),certified_eligible=0 if remaining else 0,fully_assessed_size=0 if not remaining else None,unassessed_remaining=len(remaining)))
primary=[r for r in good if not r['known_reference_rejection']]
summary=dict(status='feasibility_screen_complete_not_frozen',candidate_instances=len(rows),numbered_instances=len(good),sequence_or_numbering_unassessed=len(rows)-len(good),known_reference_rejected=len(good)-len(primary),primary_screen_remaining=len(primary),primary_remaining_ids=[r['INSTANCE'] for r in primary],numbered_kind_counts=dict(Counter(r['kind'] for r in good)),antigen_rejected=sum(r['antigen_max_identity']>=.4 for r in good),CDR_rejected=sum(r['cdr_max_identity']>=.7 for r in good),H3_rejected=sum(r['cdrh3_max_identity']>=.8 for r in good),certified_eligible=0,qualifying_complexes=0,qualifying_antibody=0,qualifying_nanobody=0,clusters=0,freeze=False,freeze_manifest=None,freeze_manifest_sha256=None,profile_version=profile['profile_version'],profile_sha256_before=pin,profile_sha256_after=digest(PROFILE),reference_set_hash=refs['reference_hash'],mmseqs_command=cmd,reference_heavy_numberings=len(heavy),reference_unit_pairings=len(pairs),grid=grid,slurm_job_id=os.environ['SLURM_JOB_ID'],no_model_evaluated=True,remaining_caveats=(["Remaining candidates require complete donor numbering/provenance closure and exact native preparation before eligibility"] if primary else []))
atomic_json(R/'assessed-candidates.json',rows);atomic_json(R/'feasibility.json',summary)
print(json.dumps(summary,indent=2),flush=True)
