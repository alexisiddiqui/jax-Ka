import csv,gzip,hashlib,io,json,re,sqlite3,zipfile,os,shutil,tempfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pkabench.runtime import require_compute,atomic_json,digest
require_compute(threads=8,allow_comp1400=True)
from biotite.structure.io import pdbx
from biotite.sequence import ProteinSequence
from biotite.structure import get_residues
H=Path.home();R=H/'_runtime/sabdab-v7-hardtest-v1';L=H/'_runtime/af-alt-store-plan-20261126'
scratch=tempfile.TemporaryDirectory(prefix='v7-hardtest-legacy-');local_db=Path(scratch.name)/'references.sqlite';shutil.copyfile(R/'references.sqlite',local_db)
con=sqlite3.connect(local_db);con.execute('pragma journal_mode=OFF');con.execute('pragma synchronous=OFF');info=json.loads((R/'reference-inventory.json').read_text())
seqs=dict(con.execute('select key,sequence from sequences')); legacy=list(csv.DictReader((L/'legacy-afdb.tsv').open(),delimiter='\t'))
available={r['accession'] for r in legacy if r['status']=='ok' and r['zip']=='afdb-train.zip'}
def extract(task):
 name,raw=task
 if raw[:2]==b'\x1f\x8b':raw=gzip.decompress(raw)
 f=pdbx.CIFFile.read(io.StringIO(raw.decode()));cat=f.block.get('entity_poly')
 if cat is not None and 'pdbx_seq_one_letter_code_can' in cat:
  return name,[re.sub(r'\s+','',s) for s in cat['pdbx_seq_one_letter_code_can'].as_array(str)]
 atoms=pdbx.get_structure(f,model=1,altloc='first',use_author_fields=False);out=[]
 for chain in dict.fromkeys(atoms.chain_id):
  _,names=get_residues(atoms[atoms.chain_id==chain]);letters=[]
  for n in names:
   try:letters.append(ProteinSequence.convert_letter_3to1(n))
   except KeyError:letters.append('X')
  out.append(''.join(letters))
 return name,out
models=0;members=0;added=0
with zipfile.ZipFile(L/'afdb-train.zip') as archive,ProcessPoolExecutor(8) as pool:
 names=[n for n in archive.namelist() if n.endswith(('.cif','.cif.gz'))]
 for start in range(0,len(names),128):
  tasks=[(n,archive.read(n)) for n in names[start:start+128]]
  for name,seq in pool.map(extract,tasks,chunksize=8):
   models+=1
   for j,s in enumerate(seq):
    if not s:raise ValueError('empty legacy donor chain')
    k='s'+hashlib.sha256(s.encode()).hexdigest()[:20]
    if k not in seqs:seqs[k]=s;con.execute('insert into sequences values (?,?)',(k,s));added+=1
    con.execute('insert into memberships values (?,?,?,?)',('legacy_af:'+name,str(j),k,'legacy_store_apo_source_model'));members+=1
con.commit();con.close();shutil.copyfile(local_db,R/'references.sqlite.pending');(R/'references.sqlite.pending').replace(R/'references.sqlite');scratch.cleanup()
info['pins'][str(L/'afdb-train.zip')]=digest(L/'afdb-train.zip');info['pins'][str(L/'legacy-afdb.tsv')]=digest(L/'legacy-afdb.tsv')
info['counts']['legacy_store_apo_source_model']=members;info['unique_sequences']=len(seqs);info['reference_hash']=hashlib.sha256(json.dumps(sorted(seqs.items()),separators=(',',':')).encode()).hexdigest()
info['legacy_apo_donor_scope']='All models in the local historical AF archive are included, conservatively beyond v7-recipient matches. This is the source geometry class of legacy store-apo-v1; complete remote store-to-model donor lineage is not certified by the local sampled replay.'
info['legacy_models']=models;info['legacy_additional_sequences']=added;info['legacy_manifest_available_accessions']=len(available);info['legacy_slurm_job_id']=os.environ['SLURM_JOB_ID']
import pyarrow.parquet as pq
base=H/'_runtime/sabdab-v7-exposure-v1/inventory-v3/units.parquet'
base_rows=pq.read_table(base,columns=['unit_id','source','original_role']).to_pylist()
base_ids={r['unit_id'] for r in base_rows}
info['native_reference_units_by_source_role']=dict(Counter(r['source']+'/'+r['original_role'] for r in base_rows if r['source']!='sabdab'))
missing=[];v7counts={}
for source in ['pinder','pkpdb']:
 for suffix,role in [('', 'train'),('-val','validation')]:
  path=H/'_runtime/sabdab-v7-native-training-v1/pools-v2'/(source+suffix+'.tsv')
  members=list(csv.DictReader(path.open(),delimiter='\t'));v7counts[source+'/'+role]=len(members)
  missing += [r['unit_id'] for r in members if r['unit_id'] not in base_ids]
  info['pins'][str(path)]=digest(path)
info['v7_pool_reference_coverage_counts']=v7counts;info['v7_pool_units_missing_from_reference_inventory']=missing
info['sequence_set_sha256']=info['reference_hash']
info['reference_database_sha256']=digest(R/'references.sqlite')
info['reference_hash']=hashlib.sha256(json.dumps(dict(sequence_set_sha256=info['sequence_set_sha256'],reference_database_sha256=info['reference_database_sha256'],pins=info['pins']),sort_keys=True,separators=(',',':')).encode()).hexdigest()
atomic_json(R/'reference-inventory.json',info)
with (R/'reference.fasta').open('w') as f:
 for k,s in sorted(seqs.items()):f.write('>'+k+'\n'+s+'\n')
print('legacy archive',models,'models',info['counts']['legacy_store_apo_source_model'],'chains',added,'additional sequences','total',len(seqs),flush=True)
