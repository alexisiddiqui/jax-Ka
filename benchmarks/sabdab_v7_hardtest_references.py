from pathlib import Path
import csv,gzip,hashlib,io,json,os,re,sqlite3,shutil,tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pkabench.runtime import require_compute,atomic_json,digest
require_compute(threads=8,allow_comp1400=True)
import pyarrow.parquet as pq
from biotite.structure.io import pdbx
from pkatrain.augmentation_store import AugmentationStore
H=Path.home(); R=H/'_runtime/sabdab-v7-hardtest-v1';I=H/'_runtime/sabdab-v7-exposure-v1/inventory-v3'
scratch=tempfile.TemporaryDirectory(prefix='v7-hardtest-ref-')
local_db=Path(scratch.name)/'references.sqlite'
con=sqlite3.connect(local_db)
con.execute('pragma journal_mode=OFF');con.execute('pragma synchronous=OFF')
con.executescript('create table if not exists sequences(key text primary key,sequence text not null); create table if not exists memberships(unit text,chain text,key text,kind text); create table if not exists domains(unit text,chain text,key text,chain_type text,numbering text);')
con.executescript('delete from sequences; delete from memberships; delete from domains;');con.commit()
seqs={};counts=Counter();pins={}
def pin(p):pins[str(p)]=digest(p)
def add(s,unit,chain,kind):
 s=re.sub(r'\s+','',s).upper()
 if not s or not s.isalpha():return
 k='s'+hashlib.sha256(s.encode()).hexdigest()[:20]
 if k not in seqs:seqs[k]=s;con.execute('insert or ignore into sequences values (?,?)',(k,s))
 con.execute('insert into memberships values(?,?,?,?)',(unit,chain,k,kind));counts[kind]+=1
 return k
pin(I/'sequences.fasta');pin(I/'sequence-membership.parquet');pin(I/'units.parquet')
n=None;ss={}
for line in (I/'sequences.fasta').open():
 if line.startswith('>'):n=line[1:].strip();ss[n]=''
 else:ss[n]+=line.strip()
for r in pq.read_table(I/'sequence-membership.parquet').to_pylist():
 add(ss[r['sequence_key']],r['unit_id'],r['chain_id'],r['sequence_kind'])
numbering={}
for name in ['numbering-cached.json','numbering-new.json']:
 pin(I/name);numbering.update(json.loads((I/name).read_text())['numbered'])
for r in pq.read_table(I/'sequence-membership.parquet').to_pylist():
 for d in numbering.get(r['sequence_key'],[]):
  if 'numbering' in d:con.execute('insert into domains values (?,?,?,?,?)',(r['unit_id'],r['chain_id'],r['sequence_key'],d['chain_type'],json.dumps(d['numbering'])))
o=H/'_runtime/sabdab-v7-overlap-v1/inputs/metadata/splits_final/abag_split.csv';pin(o)
rows=list(csv.DictReader(o.open()))
for r in rows:
 uid='sabdab:'+r['INSTANCE']
 for c in ['H','L']:
  for field in [c+'seq',c+'seq_expected','V'+c+'_numerable_seq']:
   if r[field]:add(r[field],uid,r[c+'chain'],'all_official_'+field)
  if r['V'+c+'_numbering_list']:
   num=[[int(p),str(i).strip(),aa] for aa,(p,i) in json.loads(r['V'+c+'_numbering_list']) if aa!='-']
   con.execute('insert into domains values (?,?,?,?,?)',(uid,r[c+'chain'],'official',c,json.dumps(num)))
 if r['agchains']:
  for chain,typ,obs,exp in zip(r['agchains'].split('/'),r['agtypes'].split('/'),r['agresolvedseqs'].split('/'),r['agexpectedseqs'].split('/')):
   if typ in ['PROTEIN','PEPTIDE']:
    for name,seq in [('resolved',obs),('expected',exp)]:
     if seq:add(seq,uid,chain,'all_official_antigen_'+name)
con.commit();print('native/official',len(seqs),dict(counts),flush=True)
# Read all acquired AF model chains, a conservative superset of models actually used.
# Worker receives complete CIF bytes from immutable packed cache, never downloads.
def extract(task):
 acc,raw=task
 if raw[:2]==b'\x1f\x8b':raw=gzip.decompress(raw)
 f=pdbx.CIFFile.read(io.StringIO(raw.decode()));cat=f.block.get('entity_poly')
 if cat is not None and 'pdbx_seq_one_letter_code_can' in cat:
  seq=cat['pdbx_seq_one_letter_code_can'].as_array(str)
  return acc,[re.sub(r'\s+','',s) for s in seq]
 from biotite.sequence import ProteinSequence
 from biotite.structure import get_residues
 atoms=pdbx.get_structure(f,model=1,altloc='first',use_author_fields=False)
 seq=[]
 for chain in dict.fromkeys(atoms.chain_id):
  _,names=get_residues(atoms[atoms.chain_id==chain]);letters=[]
  for name in names:
   try:letters.append(ProteinSequence.convert_letter_3to1(name))
   except KeyError:letters.append('X')
  if letters:seq.append(''.join(letters))
 if not seq:raise ValueError('AF lacks readable protein chain '+acc)
 return acc,seq
for source in ['cached','new']:
 p=H/'_runtime/afdb-v7-release-v1/run/models'/source;pin(p/'manifest.json');pin(p/'index.json')
 with AugmentationStore(p) as store:
  tasks=[]
  for row in store.rows:
   if row['summary']['status']=='available':
    frame=store.raw(row['id']);raw=frame['arrays']['cif'].tobytes()
    if hashlib.sha256(raw).hexdigest()!=frame['metadata']['model_sha256']:raise ValueError('AF model changed')
    tasks.append((row['id'],raw))
    if len(tasks)==128:
     with ProcessPoolExecutor(8) as pool:
      for acc,seqs0 in pool.map(extract,tasks,chunksize=8):
       for j,s in enumerate(seqs0):add(s,'afdb:'+acc,str(j),'AF_full_model_chain')
     tasks=[]
  if tasks:
   with ProcessPoolExecutor(8) as pool:
    for acc,seqs0 in pool.map(extract,tasks,chunksize=8):
     for j,s in enumerate(seqs0):add(s,'afdb:'+acc,str(j),'AF_full_model_chain')
 con.commit();print('AF',source,'done',len(seqs),flush=True)
# Frozen route controls do not enable unaudited legacy apo views. Record this
# provenance boundary explicitly; absence of qualified routes is not a sequence screen.
route=H/'_runtime/sabdab-v7-native-training-v1/native-routes-v2/summary.json';pin(route)
audit=dict(status='reference_inventory_available_not_certificate',counts=dict(counts),unique_sequences=len(seqs),all_official_instances=len(rows),official_types=dict(Counter(r['type'] for r in rows)),reference_hash=hashlib.sha256(json.dumps(sorted(seqs.items()),separators=(',',':')).encode()).hexdigest(),pins=pins,slurm_job_id=os.environ['SLURM_JOB_ID'],legacy_apo_donor_scope='unresolved: complete legacy apo donor inventory not present in native v7 routes; passing cases must remain unassessed unless closure established')
atomic_json(R/'reference-inventory.json',audit)
with (R/'reference.fasta').open('w') as f:
 for k,s in sorted(seqs.items()):f.write('>'+k+'\n'+s+'\n')
con.close();shutil.copyfile(local_db,R/'references.sqlite.pending');(R/'references.sqlite.pending').replace(R/'references.sqlite');(R/'references.sqlite-journal').unlink(missing_ok=True);scratch.cleanup();print(json.dumps(audit['counts']),flush=True)
