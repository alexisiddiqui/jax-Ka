"""Independent installed-aligner rejection witnesses; never certify an absence."""
import csv,hashlib,importlib.metadata,json,os,sqlite3,subprocess
from pathlib import Path
from Bio.Align import PairwiseAligner,substitution_matrices
from pkabench.runtime import require_compute,atomic_json,digest
require_compute(threads=8,allow_comp1400=True)
H=Path.home();R=H/'_runtime/sabdab-v7-hardtest-v1'
rows=json.loads((R/'assessed-candidates.json').read_text())
selected=[r for r in rows if r['status']=='numbered']
queries={v['sequence_key']:v['sequence'] for r in selected for v in r['antigen_sequences']}
universe=json.loads((R/'reference-inventory.json').read_text())
official=H/'_runtime/sabdab-v7-overlap-v1/inputs/metadata/splits_final/abag_split.csv'
verified={};lineage={}
for row in csv.DictReader(official.open()):
 for chain,typ,seq in zip(row['agchains'].split('/'),row['agtypes'].split('/'),row['agresolvedseqs'].split('/')):
  if typ not in ['PROTEIN','PEPTIDE'] or not seq:continue
  assert len(seq)>=5 and set(seq)<=set('ACDEFGHIKLMNPQRSTVWY')
  key='s'+hashlib.sha256(seq.encode()).hexdigest()[:20];verified[key]=seq
  lineage.setdefault(key,dict(unit_id='sabdab:'+row['INSTANCE'],chain=chain,type=typ,kind='published_retained_resolved_antigen',ab_ag_split=row['ab_ag_split']))
references=list(verified.items())
# Test short reference chains first. This ordering changes speed only: any
# identity>=50% witness at the predeclared coverage excludes every grid cell.
references.sort(key=lambda r:(len(r[1]),r[0]))
a=PairwiseAligner(mode='local',substitution_matrix=substitution_matrices.load('BLOSUM62'),open_gap_score=-11,extend_gap_score=-1)
evidence=[];commands=[];all_hits=[]
for qkey,q in queries.items():
 best=None;compared=0
 for tkey,t in references:
  compared+=1
  try:z=a.align(q,t)[0]
  except IndexError:continue
  blocks=z.coordinates;qa=[];ta=[]
  for j in range(blocks.shape[1]-1):
   q0,q1=map(int,blocks[0,j:j+2]);t0,t1=map(int,blocks[1,j:j+2]);dq=q1-q0;dt=t1-t0
   if dq and dt:
    assert dq==dt;qa.append(q[q0:q1]);ta.append(t[t0:t1])
   elif dq:qa.append(q[q0:q1]);ta.append('-'*dq)
   elif dt:qa.append('-'*dt);ta.append(t[t0:t1])
  qaln=''.join(qa);taln=''.join(ta)
  if not qaln:continue
  ni=sum(x==y and x!='-' for x,y in zip(qaln,taln));al=len(qaln);qs,qe=int(blocks[0,0])+1,int(blocks[0,-1]);ts,te=int(blocks[1,0])+1,int(blocks[1,-1]);cov=max((qe-qs+1)/len(q),(te-ts+1)/len(t));identity=ni/al
  if cov>=.5 and (best is None or identity>best['identity']):
   best=dict(query=qkey,target=tkey,identity=identity,coverage=cov,nident=ni,alnlen=al,qstart=qs,qend=qe,qlen=len(q),tstart=ts,tend=te,tlen=len(t),qaln=qaln,taln=taln)
  if best is not None and best['identity']>=.5:break
 if best is not None:
  best['comparisons_before_witness']=compared;best['reference_lineage']=lineage[best['target']];evidence.append(best)
  all_hits.append('\t'.join(map(str,[qkey,best['target'],best['qaln'],best['taln'],best['qstart'],best['qend'],best['qlen'],best['tstart'],best['tend'],best['tlen']]))+'\n')
 print(qkey,'comparisons',compared,'best',None if best is None else (best['identity'],best['coverage']),flush=True)
# Use only positively verified protein/peptide chains for final witnesses.
with (R/'antigen-hits.tsv').open('w') as f:f.writelines(all_hits)
atomic_json(R/'all-target-validation.json',dict(query_sequences=len(queries),candidate_instances=len(selected),candidate_ids=[r['INSTANCE'] for r in selected],targets=len(references),reference_universe_unique_sequences=universe['unique_sequences'],verified_reference_source_sha256=digest(official),excluded_nonprotein_witness=dict(sequence='AX',key='sbbe96fa9f44ea0fcf38b',unit_id='pkpdb:1loc',description='MURAMYL-DIPEPTIDE D-ALA-D-IGLN'),comparison_policy='Seed-free local alignment; short references first; early reject on a positive witness that excludes every grid cell. No negative result is certified.',tool='Biopython PairwiseAligner',version=importlib.metadata.version('biopython'),parameters=dict(mode='local',substitution_matrix='BLOSUM62',open_gap_score=-11,extend_gap_score=-1),evidence=evidence,all_grid_survivors_have_positive_witness=all(any(v['query']==ag['sequence_key'] and v['identity']>=.5 for ag in row['antigen_sequences'] for v in evidence) for row in selected if row['cdr_max_identity']<.8 and row['cdrh3_max_identity']<.8),profile_sha256=digest(H/'jax-Ka-v7-hardtest/config/hardtest-profile-v1.json'),slurm_job_id=os.environ['SLURM_JOB_ID'],MMseqs_all_pair_export='Earlier five-query attempt computed 517490 alignments; convertalis crashed; no results accepted from that failed export'))
subprocess.run([str(H/'_runtime/jax-Ka/anm-pilot-v1/env/bin/python'),str(R/'assess.py')],env=dict(os.environ,HARDTEST_REUSE_ANTIGEN_HITS='1'),check=True)
