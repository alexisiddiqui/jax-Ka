import gzip,hashlib,io,json,os,re,sqlite3,subprocess
from pathlib import Path
from pkabench.runtime import require_compute,atomic_json
require_compute(threads=8,allow_comp1400=True)
from biotite.structure.io import pdbx
from biotite.sequence import ProteinSequence
H=Path.home();R=H/'_runtime/sabdab-v7-hardtest-v1';rows=json.loads((R/'candidates.json').read_text());con=sqlite3.connect(R/'candidates.sqlite')
seqs={};out=[]
def add(s):
 k='s'+hashlib.sha256(s.encode()).hexdigest()[:20];seqs[k]=s;return k
for row in rows:
 r=dict(row);r['status']='unassessed';r['antigen_sequences']=[];r['antibody_sequences']={}
 try:
  data=con.execute('select cif_gz from structures where pdb=?',(r['pdb_id'],)).fetchone()[0]
  f=pdbx.CIFFile.read(io.StringIO(gzip.decompress(data).decode()));poly=f.block['entity_poly'];entities={str(e) for e,t in zip(poly['entity_id'].as_array(str),poly['type'].as_array(str)) if str(t).strip().lower()=='polypeptide(l)'}
  cat=f.block['atom_site'];labels=cat['label_asym_id'].as_array(str);auth=cat['auth_asym_id'].as_array(str);ent=cat['label_entity_id'].as_array(str);model=cat['pdbx_PDB_model_num'].as_array(str);resid=cat['label_seq_id'].as_array(str);names=cat['label_comp_id'].as_array(str)
  chains={};seen=set()
  for a,l,e,m,p,n in zip(auth,labels,ent,model,resid,names):
   if m!='1' or e not in entities or (l,p) in seen:continue
   seen.add((l,p))
   try:aa=ProteinSequence.convert_letter_3to1(n)
   except KeyError:aa='X'
   chains.setdefault(a,{}).setdefault(l,[]).append(aa)
  def sequence(chain):
   if chain not in chains or len(chains[chain])!=1:raise ValueError('missing/ambiguous author protein chain '+chain)
   s=''.join(next(iter(chains[chain].values())))
   if 'X' in s:raise ValueError('nonstandard/unknown observed residues '+chain)
   return s
  antigens=[x.strip() for x in re.split(r'[/|;,]',r['antigen_chain']) if x.strip()]
  types=[x.strip() for x in re.split(r'[/|;,]',r['antigen_type']) if x.strip()]
  # Summary types are DISTINCT types, not parallel to author chain names.
  # The mmCIF polypeptide entities establish which listed chains are proteins.
  for chain in dict.fromkeys(antigens):
   if chain not in chains:continue
   s=sequence(chain)
   if len(s)<5:raise ValueError('antigen shorter than retained ML minimum')
   r['antigen_sequences'].append(dict(chain=chain,sequence_key=add(s),sequence=s))
  if not r['antigen_sequences']:raise ValueError('no retained protein/peptide chain')
  for role in ['H','L']:
   chain=r[role+'chain']
   if chain and chain!='+':
    s=sequence(chain);r['antibody_sequences'][role]=dict(chain=chain,sequence_key=add(s),sequence=s)
  if 'H' not in r['antibody_sequences']:raise ValueError('unsupported light-only antibody')
  if 'L' not in r['antibody_sequences'] and r['type'] not in ['SD-H','VHH','NANOBODY']:raise ValueError('H-only input is not an explicitly single-heavy-domain antibody')
  if r['Hchain']==r['Lchain']:raise ValueError('ambiguous shared H/L physical chain')
  if set(antigens)&{r['Hchain'],r['Lchain']}:raise ValueError('antibody/antigen chain-role overlap')
  r['status']='sequence_assessed'
 except Exception as e:r['reason']=str(e)
 out.append(r)
atomic_json(R/'candidate-sequences.json',out)
number={v['sequence_key']:v['sequence'] for r in out if r['status']=='sequence_assessed' for v in r['antibody_sequences'].values()}
atomic_json(R/'candidate-numbering-input.json',number)
with (R/'candidate-antigen.fasta').open('w') as f:
 ag={v['sequence_key']:v['sequence'] for r in out if r['status']=='sequence_assessed' for v in r['antigen_sequences']}
 for k,s in sorted(ag.items()):f.write('>'+k+'\n'+s+'\n')
print('candidates',len(out),'sequence assessed',sum(r['status']=='sequence_assessed' for r in out),'antigen seq',len(ag),'Ab seq',len(number),flush=True)
if number:
 subprocess.run([str(H/'_runtime/envs/anarci-v1/bin/python'),str(H/'jax-Ka-v7-hardtest/benchmarks/sabdab_reference_numbering.py'),str(R/'candidate-numbering-input.json'),str(R/'candidate-numbering.json'),'--workers','8'],check=True,env=dict(os.environ,PATH=str(H/'_runtime/envs/anarci-v1/bin')+':'+os.environ['PATH']))
else:atomic_json(R/'candidate-numbering.json',dict(numbered={}))
