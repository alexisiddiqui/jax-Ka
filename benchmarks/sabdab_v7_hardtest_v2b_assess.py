"""Integer-count CDR assessment after the v2b mandatory antigen control gate."""
from sabdab_v7_hardtest_v2b import *
import numpy as np
INTERVALS=[(27,38),(56,65),(105,117)]
def domain(num):return {(int(p),str(i).strip()):a for p,i,a in num if a and a!='-'}
def complete(d):return all(any(lo<=p<=hi for p,i in d) for lo,hi in INTERVALS)
def signature(d):return tuple(sorted((p,i,a) for (p,i),a in d.items()))
def qdomains(r,numbered):
 if 'official' in r:
  o=r['official'];out={}
  for role in ['H','L']:
   if o[role+'chain']:
    num=[[p,str(i).strip(),aa] for aa,(p,i) in json.loads(o['V'+role+'_numbering_list'])]
    out[role]=domain(num)
 else:
  out={}
  for role,v in r['antibody_sequences'].items():
   ds=[d for d in numbered.get(v['sequence_key'],[]) if (d['chain_type']=='H')==(role=='H')]
   if len(ds)!=1:raise ValueError('missing/ambiguous '+role)
   out[role]=domain(ds[0]['numbering'])
 if 'H' not in out or not all(complete(d) for d in out.values()):raise ValueError('incomplete loops')
 return out

def matrix(qs,rs,h3=False):
 positions=sorted({p for d in qs+rs for p in d if any(lo<=p[0]<=hi for lo,hi in (INTERVALS[-1:] if h3 else INTERVALS))});pi={p:i for i,p in enumerate(positions)}
 def encode(ds):
  z=np.zeros((len(ds),len(positions)),dtype=np.uint8)
  for i,d in enumerate(ds):
   for p,a in d.items():
    if p in pi:z[i,pi[p]]=ord(a)
  return z
 q=encode(qs);r=encode(rs);matches=np.zeros((len(q),len(r)),np.int32)
 for start in range(0,len(q),16):
  z=q[start:start+16];matches[start:start+16]=((z[:,None,:]==r[None,:,:])&(z[:,None,:]!=0)).sum(axis=2)
 denom=np.zeros_like(matches)
 for lo,hi in (INTERVALS[-1:] if h3 else INTERVALS):
  mask=np.array([lo<=p<=hi for p,i in positions]);denom+=np.maximum(np.count_nonzero(q[:,mask],axis=1)[:,None],np.count_nonzero(r[:,mask],axis=1)[None,:])
 return matches,denom

def refdomains(con,allowed):
 units=defaultdict(lambda:dict(H={},L={}))
 for uid,chain,key,typ,num in con.execute('select * from domains'):
  if allowed is not None and uid not in allowed:continue
  d=domain(json.loads(num))
  if complete(d):units[uid]['H' if typ=='H' else 'L'][signature(d)]=d
 heavy={};pairs={}
 for uid,u in sorted(units.items()):
  for hk,h in u['H'].items():
   heavy.setdefault(hk,(uid,h))
   if u['L']:
    for lk,l in u['L'].items():pairs.setdefault((hk,lk),(uid,h,l))
   else:pairs.setdefault((hk,()),(uid,h,{}))
 return list(heavy.values()),list(pairs.values())

def assess(name):
 if (R/('v2b-'+name+'-feasibility.json')).exists():
  assert read(R/('v2b-'+name+'-feasibility.json'))['profile_sha256']==PROFILE
  print(name,'already assessed; retained',flush=True);return
 assert read(R/'v2b-search-sanity.json')['status']=='passed'
 rows=read(R/('v2b-'+name+'-inputs.json'));ag=read(R/('v2b-'+name+'-antigen.json'))['evidence'];numbered=read(R/'candidate-numbering.json')['numbered']
 scope=read(R/'v2b-reference-scope.json');allowed=set(scope['train_unit_ids']+scope['donor_unit_ids']) if name=='nested' else None
 con=sqlite3.connect(f'file:{V}/references.sqlite?mode=ro',uri=True);heavy,pairs=refdomains(con,allowed);con.close()
 good=[];qh=[];ql=[]
 for r in rows:
  r['antigen_max_identity']=max((ag.get(v['sequence_key'],{}).get('identity',0) for v in r.get('antigen_sequences',[])),default=0)
  r['antigen_evidence']=[dict(candidate_chain=v['chain'],**ag[v['sequence_key']]) for v in r.get('antigen_sequences',[]) if v['sequence_key'] in ag]
  r.pop('known_reference_rejection',None)
  if r['status']!='numbered':continue
  try:ds=qdomains(r,numbered)
  except Exception as e:r.update(status='unassessed',reason=str(e));continue
  good.append(r);qh.append(ds['H']);ql.append(ds.get('L',{}));r['kind']='antibody' if ds.get('L') else 'nanobody'
 print(name,len(good),'query antibodies;',len(heavy),'heavy refs;',len(pairs),'pairings',flush=True)
 for start in range(0,len(good),48):
  group=good[start:start+48];qh0=qh[start:start+48];ql0=ql[start:start+48]
  hn,hd=matrix(qh0,[h for uid,h in heavy]);hh,dh=matrix(qh0,[h for uid,h in heavy],True)
  pn,pd=matrix(qh0,[h for uid,h,l in pairs]);ln,ld=matrix(ql0,[l for uid,h,l in pairs]);has_light=np.array([bool(l) for uid,h,l in pairs])
  for ix,r in enumerate(group):
   if r['kind']=='nanobody':n=hn[ix];d=hd[ix];scores=n/np.maximum(d,1);j=int(scores.argmax());uid,h=heavy[j];light={}
   else:
    n=pn[ix]+np.where(has_light,ln[ix],0);d=pd[ix]+np.where(has_light,ld[ix],0);scores=n/np.maximum(d,1);j=int(scores.argmax());uid,h,light=pairs[j]
   h3scores=hh[ix]/np.maximum(dh[ix],1);jh=int(h3scores.argmax())
   r.update(cdr_max_identity=float(scores[j]),cdr_reference=uid,cdr_nident=int(n[j]),cdr_denominator=int(d[j]),cdrh3_max_identity=float(h3scores[jh]),cdrh3_reference=heavy[jh][0],cdrh3_nident=int(hh[ix,jh]),cdrh3_denominator=int(dh[ix,jh]),cdr_reference_numbering=dict(H=[list(x) for x in signature(h)],L=[list(x) for x in signature(light)]),cdrh3_reference_numbering=[list(x) for x in signature(heavy[jh][1])])
   r['known_reference_rejection']=r['antigen_max_identity']>=.4 or r['cdr_max_identity']>=.7 or r['cdrh3_max_identity']>=.8
  print(name,'CDR',min(start+48,len(good)),'/',len(good),flush=True)
 grid=[]
 for at in [.3,.4,.5]:
  for ct in [.6,.7,.8]:
   remaining=[r for r in good if r['antigen_max_identity']<at and r['cdr_max_identity']<ct and r['cdrh3_max_identity']<.8]
   grid.append(dict(antigen_threshold=at,cdr_threshold=ct,known_reference_screen_remaining=len(remaining),pdb_entries=len({r['pdb_id'] for r in remaining}),ids=[r['INSTANCE'] for r in remaining]))
 remaining=[r for r in good if not r['known_reference_rejection']]
 save(name+'-assessed',rows)
 save(name+'-feasibility',dict(set='nested-strict' if name=='nested' else 'external-strict',input_complexes=len(rows),numbered=len(good),unassessed=len(rows)-len(good),kind_counts=dict(Counter(r['kind'] for r in good)),antigen_rejected=sum(r['antigen_max_identity']>=.4 for r in good),cdr_rejected=sum(r['cdr_max_identity']>=.7 for r in good),h3_rejected=sum(r['cdrh3_max_identity']>=.8 for r in good),joint_rejected=len(good)-len(remaining),remaining=len(remaining),remaining_ids=[r['INSTANCE'] for r in remaining],grid=grid,reference_heavy=len(heavy),reference_pairings=len(pairs),profile_sha256=PROFILE,job=os.environ['SLURM_JOB_ID'],reference_scope_sha256=digest(R/'v2b-reference-scope.json')))
 print(name,'PRIMARY REMAINING',len(remaining),[r['INSTANCE'] for r in remaining],flush=True)
if __name__=='__main__':
 names=sys.argv[1:] or ['nested','external']
 for name in names:assess(name)
 if 'external' in names:
  from sabdab_v7_hardtest_v2b_clusters import run
  run('external')
