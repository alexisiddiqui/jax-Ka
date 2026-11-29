"""Unmasked, prefilter-free profile-v2 continuation. Run only on Slurm CPU."""
from pathlib import Path
import csv,json,os,sqlite3,subprocess,sys,time,hashlib,math
from collections import Counter,defaultdict
from pkabench.runtime import require_compute,atomic_json,digest
require_compute(threads=8,allow_comp1400=True)
H=Path.home();R=H/'_runtime/sabdab-v7-hardtest-v2';V=H/'_runtime/sabdab-v7-hardtest-v1';C=H/'jax-Ka-v7-hardtest'
MM=H/'_runtime/jax-Ka/pkabench/audits/foldbench-full-v1/tools/mmseqs/bin/mmseqs'
P=R/'hardtest-profile-v2.json';PROFILE='201ffe3206e50f593424674c6f8260e064d4c7d9fdc76f7b5de514d5b58a4af2'
assert digest(P)==PROFILE
B=H/'_runtime/sabdab-v7-build-audit-v1';T=H/'_runtime/sabdab-v7-native-training-v1'
def read(p):return json.loads(Path(p).read_text())
def save(n,x):atomic_json(R/('v2b-'+n+'.json'),x)
def key(s):return 's'+hashlib.sha256(s.encode()).hexdigest()[:20]
def fasta(p,seqs):
 with p.open('w') as f:
  for k,s in sorted(seqs.items()):f.write(f'>{k}\n{s}\n')
def parse(line):
 q,t,qa,ta,qs,qe,ql,ts,te,tl=line.rstrip('\n').split('\t');qs,qe,ql,ts,te,tl=map(int,[qs,qe,ql,ts,te,tl]);assert len(qa)==len(ta)>0
 ni=sum(a==b and a!='-' for a,b in zip(qa,ta));paired=sum(a!='-' and b!='-' for a,b in zip(qa,ta))
 return dict(query=q,target=t,qaln=qa,taln=ta,qstart=qs,qend=qe,qlen=ql,tstart=ts,tend=te,tlen=tl,nident=ni,alnlen=len(qa),paired=paired,identity=ni/len(qa),qcov=(qe-qs+1)/ql,tcov=(te-ts+1)/tl)
def qualifies(v):
 return (v['paired']>=8 and v['qcov']>=.5) if v['qlen']<30 else (v['paired']>=20 and (v['qcov']>=.5 or (v['tlen']>=30 and v['tcov']>=.5)))
def search(name,queries,refs):
 """Actual nofilter mode; exhaustive-search alone is not a no-prefilter switch."""
 root=R/('v2b-'+name);root.mkdir(exist_ok=False);qf=root/'query.fasta';tf=root/'reference.fasta';fasta(qf,queries);fasta(tf,refs)
 cmds=[[str(MM),'createdb',str(qf),str(root/'qdb'),'--dbtype','1'],[str(MM),'createdb',str(tf),str(root/'tdb'),'--dbtype','1'],[str(MM),'search',str(root/'qdb'),str(root/'tdb'),str(root/'result'),str(root/'tmp'),'--prefilter-mode','2','--mask','0','--mask-lower-case','0','--comp-bias-corr','0','--min-seq-id','0','-c','0','-a','1','--alignment-mode','3','--seq-id-mode','0','--max-seqs','1000000','--max-accept','1000000','--max-rejected','1000000','-e','1000000','--threads','8','--split-memory-limit','12G'],[str(MM),'convertalis',str(root/'qdb'),str(root/'tdb'),str(root/'result'),str(root/'all-hits.tsv'),'--threads','8','--format-output','query,target,qaln,taln,qstart,qend,qlen,tstart,tend,tlen']]
 receipt=dict(commands=cmds[:3],unused_convertalis_template=cmds[3],queries=len(queries),references=len(refs),pair_count=len(queries)*len(refs),query_sha256=digest(qf),reference_sha256=digest(tf),profile_sha256=PROFILE,slurm_job_id=os.environ['SLURM_JOB_ID'],start_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat());save(name+'-command',receipt)
 start=time.monotonic()
 with (root/'mmseqs.log').open('w') as log:
  for cmd in cmds[:3]:
   print('RUN',name,cmd[1],flush=True);subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
 native_export(root)
 receipt.update(exporter='native CIGAR decoder (convertalis SIGSEGV on installed nofilter results)',wall_seconds=time.monotonic()-start,all_hits_sha256=digest(root/'all-hits.tsv'));save(name+'-command',receipt)
 return root/'all-hits.tsv'
def inventory():
 import pyarrow.parquet as pq
 originals={str(p):digest(p) for p in R.iterdir() if p.is_file() and not p.name.startswith('v2b-') and not p.name.startswith('run-v2b')}
 save('run41-pins',originals)
 official=list(csv.DictReader((H/'_runtime/sabdab-v7-overlap-v1/inputs/metadata/splits_final/abag_split.csv').open()))
 off={r['INSTANCE']:r for r in official};pool=list(csv.DictReader((T/'pools-v2/sabdab-val.tsv').open(),delimiter='\t'));assert len(pool)==573
 prepared={r['unit_id']:r for r in pq.read_table(B/'sabdab/units.parquet').to_pylist()}
 nested=[]
 for r in pool:
  o=off[r['id']];p=prepared[r['unit_id']];assert o['ab_ag_split']=='test' and p['operational_role']=='validation'
  nested.append(dict(INSTANCE=r['id'],unit_id=r['unit_id'],pdb_id=o['PDB_ID'][-4:].lower(),kind='antibody' if o['Lchain'] else 'nanobody',status='numbered',set='nested-strict',antigen_sequences=[dict(chain=c['chain'],sequence=c['sequence'],sequence_key=c['sequence_key']) for c in p['chains'] if c['side']=='B'],official=o,native=p,pool=r))
 external=read(V/'assessed-candidates.json')
 for r in external:r.update(set='external-strict',unit_id='sabdab:'+r['INSTANCE'])
 save('nested-inputs',nested);save('external-inputs',external)
 con=sqlite3.connect(f'file:{V}/references.sqlite?mode=ro',uri=True);refs=dict(con.execute('select key,sequence from sequences'));con.close()
 ag={v['sequence_key']:v['sequence'] for r in nested+external for v in r.get('antigen_sequences',[])}
 oldkeys=['s51f746e325da09810c7d','s5c4c411576e9ec4bbb47','sd41cd728411887f7cef5'];ordered=sorted(ag,key=lambda k:(len(ag[k]),k))
 def entropy(s):return -sum(n/len(s)*math.log2(n/len(s)) for n in Counter(s).values())
 lc=[k for k in ordered if k not in oldkeys and len(ag[k])>=8 and entropy(ag[k])<=3.0]
 # Fixed rule: lowest Shannon entropy, then sequence key; no search outcome used.
 second=min(lc,key=lambda k:(entropy(ag[k]),k)) if lc else None
 extra=[ordered[0],second,ordered[len(ordered)//2]];selected=oldkeys+[k for k in extra if k is not None]
 assert len(selected)==len(set(selected)),selected
 controls={k:ag[k] for k in selected};reasons=['run41_227','run41_53','run41_1671','shortest_any_length']+(['second_low_complexity_lowest_entropy'] if second else [])+['median_by_length_then_key']
 save('control-selection',dict(rule='run41 three; shortest all candidate antigens; lowest entropy other antigen >=8aa with entropy<=3.0 bits (if present); upper median length; sequence key tie-breaks',controls=[dict(key=k,length=len(ag[k]),entropy=entropy(ag[k]),reason=reason,sequence=ag[k],lineage=[dict(set=r['set'],instance=r['INSTANCE'],chain=v['chain']) for r in nested+external for v in r.get('antigen_sequences',[]) if v['sequence_key']==k]) for k,reason in zip(selected,reasons)]))
 for k,s in controls.items():
  for copy in [1,2]:refs[f'spike{copy}_{k}']=s
 hits=search('sanity',controls,refs);found={};counts=Counter()
 for line in hits.open():
  v=parse(line);counts[v['query']]+=1
  if v['target'].startswith('spike'):found[v['query']+'|'+v['target']]=v
 expected=[k+'|spike'+str(n)+'_'+k for k in controls for n in [1,2]]
 passed=all(k in found and found[k]['identity']==1 and found[k]['qcov']==1 and found[k]['tcov']==1 for k in expected)
 save('search-sanity',dict(status='passed' if passed else 'STOP_search_sanity_failed',expected=expected,evidence=list(found.values()),hit_counts=dict(counts),profile_sha256=PROFILE,job=os.environ['SLURM_JOB_ID']))
 assert passed,'Mandatory exact 100%/100% controls failed; STOP'
 print('SANITY PASSED',len(expected),flush=True)

def screen():
 assert read(R/'v2b-search-sanity.json')['status']=='passed'
 import pyarrow.parquet as pq
 nested=read(R/'v2b-nested-inputs.json');external=read(R/'v2b-external-inputs.json')
 con=sqlite3.connect(f'file:{V}/references.sqlite?mode=ro',uri=True);allrefs=dict(con.execute('select key,sequence from sequences'))
 official=list(csv.DictReader((H/'_runtime/sabdab-v7-overlap-v1/inputs/metadata/splits_final/abag_split.csv').open()))
 train_units={'sabdab:'+r['INSTANCE'] for r in official if r['ab_ag_split']=='train'}
 train_official=set(train_units);pins={}
 for source in ['pinder','pkpdb']:
  p=T/'pools-v2'/(source+'.tsv');train_units.update(r['unit_id'] for r in csv.DictReader(p.open(),delimiter='\t'));pins[str(p)]=digest(p)
 # AF donors are selected by train recipient, using explicit current route lineage.
 donor_units=set();donor_artifacts=[]
 for source in ['pinder','pkpdb','sabdab']:
  p=H/'_runtime/afdb-v7-release-v1/run/routes'/(source+'.json');d=read(p);pins[str(p)]=digest(p)
  for store,records in d['augmentation_role_policy']['records'].items():
   for rid,record in records.items():
    if record['recipient_unit_id'] in train_units:
     assert d['augmentation_role_policy']['unit_roles'][record['recipient_unit_id']]=='train'
     for a in record['donor_artifacts']:
      donor_units.add('afdb:'+a['accession']);donor_artifacts.append(dict(recipient=record['recipient_unit_id'],**a))
 train_members=[dict(unit=u,chain=c,key=k,kind=kind) for u,c,k,kind in con.execute('select * from memberships') if u in train_units or u in donor_units]
 train_keys={r['key'] for r in train_members};trainrefs={k:allrefs[k] for k in train_keys}
 represented={r['unit'] for r in train_members};assert not(train_units-represented),sorted(train_units-represented)[:10]
 assert not(donor_units-represented),sorted(donor_units-represented)[:10]
 # Legacy experimental donor provenance remains incomplete; never certify unknown
 # comparisons as clean. Native/official positive witnesses can still reject.
 scope=dict(training_units=len(train_units),official_train_instances=len(train_official),donor_accessions=len(donor_units),donor_artifacts=len(donor_artifacts),training_sequences=len(trainrefs),external_sequences=len(allrefs),pins=pins,profile_sha256=PROFILE,training_reference_hash=hashlib.sha256(json.dumps(sorted(trainrefs.items()),separators=(',',':')).encode()).hexdigest(),external_reference_hash=read(V/'reference-inventory.json')['reference_hash'],legacy_donor_scope='Current explicitly routed AF donors of train recipients included. Legacy store-apo donor-to-recipient closure remains unassessed; an absence cannot certify a survivor. Positive known-training witnesses suffice to reject.',train_unit_ids=sorted(train_units),donor_unit_ids=sorted(donor_units))
 save('reference-scope',scope);save('train-memberships',train_members);save('train-donor-artifacts',donor_artifacts)
 for name,rows,refs in [('nested',nested,trainrefs),('external',external,allrefs)]:
  queries={v['sequence_key']:v['sequence'] for r in rows for v in r.get('antigen_sequences',[])}
  hitpath=search(name,queries,refs)
  best={};counts=Counter();qualcount=0
  for line in hitpath.open():
   v=parse(line);counts[v['query']]+=1
   if qualifies(v):
    qualcount+=1
    if v['identity']>best.get(v['query'],{}).get('identity',-1):best[v['query']]=v
  save(name+'-antigen',dict(evidence=best,query_sequences=len(queries),all_hits=sum(counts.values()),qualifying_coverage_length_hits=qualcount,hit_counts=dict(counts),profile_sha256=PROFILE))
  print(name,'antigen done',len(best),'queries with coverage/length hit',flush=True)
 con.close()


def load_fasta(p):
 out={};k=None
 for line in p.open():
  if line.startswith('>'):k=line[1:].strip();out[k]=''
  else:out[k]+=line.strip()
 return out

def native_export(root):
 """Decode uncompressed MMseqs alignment DB and its stored CIGAR backtraces.
 All accepted records retained. MMseqs convertalis crashes on this installed
 build's nofilter results. Sequence bounds are checked; identity uses the original letters.
 """
 import re
 qseq=load_fasta(root/'query.fasta');tseq=load_fasta(root/'reference.fasta')
 qnames={int(a):b for a,b,c in csv.reader((root/'qdb.lookup').open(),delimiter='\t')};tnames={int(a):b for a,b,c in csv.reader((root/'tdb.lookup').open(),delimiter='\t')}
 files=sorted((p for p in root.glob('result.*') if p.suffix[1:].isdigit()),key=lambda p:int(p.suffix[1:]));raw=b''.join(p.read_bytes() for p in files);count=0;gapped=0;empty=[];identity_disagreements=[]
 with (root/'all-hits.tsv').open('w') as out:
  for qid,offset,size in csv.reader((root/'result.index').open(),delimiter='\t'):
   q=qnames[int(qid)];s=qseq[q];block=raw[int(offset):int(offset)+int(size)];assert block.endswith(b'\0')
   for line in block[:-1].decode().splitlines():
    tid,score,ident,ev,qs,qe,ql,ts,te,tl,cigar=line.split('\t');t=tnames[int(tid)];u=tseq[t];qs,qe,ql,ts,te,tl=map(int,[qs,qe,ql,ts,te,tl]);assert ql==len(s) and tl==len(u)
    if cigar=='0M':
     empty.append(dict(query=q,target=t,native_record=line,reason='zero-length backtrace, no aligned residue pair; cannot reject'));continue
    qa=[];ta=[];i=qs;j=ts;ops=re.findall(r'(\d+)([MID])',cigar);assert ''.join(a+b for a,b in ops)==cigar
    for n,op in ops:
     n=int(n)
     if op=='M':qa.append(s[i:i+n]);ta.append(u[j:j+n]);i+=n;j+=n
     elif op=='I':qa.append(s[i:i+n]);ta.append('-'*n);i+=n
     else:qa.append('-'*n);ta.append(u[j:j+n]);j+=n
    assert i==qe+1 and j==te+1,(q,t,cigar,qs,qe,ts,te,i,j)
    qa=''.join(qa);ta=''.join(ta);assert len(qa)==len(ta)>0
    identity=sum(a==b and a!='-' for a,b in zip(qa,ta))/len(qa)
    if abs(identity-float(ident))>=.0051:identity_disagreements.append(dict(query=q,target=t,exact_identity=identity,stored_identity=float(ident),cigar=cigar,qaln=qa,taln=ta,native_record=line))
    out.write('\t'.join(map(str,[q,t,qa,ta,qs+1,qe+1,ql,ts+1,te+1,tl]))+'\n');count+=1;gapped+=any(op!='M' for n,op in ops)
 save(root.name+'-empty-alignments',empty)
 save(root.name+'-identity-disagreements',identity_disagreements)
 save(root.name+'-export',dict(identity_disagreement_records=len(identity_disagreements),empty_alignment_records=len(empty),records=count,gapped_records=gapped,method='native uncompressed MMseqs result.index + numeric shard concatenation + CIGAR expansion; source bounds checked for every record; identity recomputed from original letters, with stored-identity disagreements retained',files={str(p):digest(p) for p in files},output_sha256=digest(root/'all-hits.tsv'),job=os.environ['SLURM_JOB_ID']))
 return root/'all-hits.tsv'

def recover_sanity():
 root=R/'v2b-sanity';hits=native_export(root);found={};counts=Counter()
 controls=read(R/'v2b-control-selection.json')['controls'];expected=[r['key']+'|spike'+str(n)+'_'+r['key'] for r in controls for n in [1,2]]
 for line in hits.open():
  v=parse(line);counts[v['query']]+=1
  if v['target'].startswith('spike'):found[v['query']+'|'+v['target']]=v
 passed=all(k in found and found[k]['identity']==1 and found[k]['qcov']==1 and found[k]['tcov']==1 for k in expected)
 save('search-sanity',dict(status='passed' if passed else 'STOP_search_sanity_failed',expected=expected,evidence=list(found.values()),hit_counts=dict(counts),profile_sha256=PROFILE,job=os.environ['SLURM_JOB_ID']))
 print('SANITY',passed,len(found),'/',len(expected),flush=True);assert passed,'Mandatory exact controls failed: STOP'


if __name__=='__main__':
 {'sanity':inventory,'screen':screen,'recover-sanity':recover_sanity}[sys.argv[1]]()
