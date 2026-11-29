"""Strict external SAbDab v7 hard-test audit. No evaluation, relaxed gates or existing writes."""
from __future__ import annotations
import argparse,csv,datetime,gzip,hashlib,io,json,os,sqlite3,subprocess,tarfile,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from pkabench.runtime import require_compute,digest,atomic_json

HOME=Path.home(); ROOT=HOME/'_runtime/sabdab-v7-hardtest-v1'
OFFICIAL=HOME/'_runtime/sabdab-v7-overlap-v1/inputs/metadata/splits_final/abag_split.csv'
PROFILE=Path(__file__).resolve().parents[1]/'config/hardtest-profile-v1.json'

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def pdbid(row):return row['PDB'].removeprefix('pdb_').lstrip('0').lower() if len(row['PDB'].removeprefix('pdb_').lstrip('0'))>=4 else row['PDB'][-4:].lower()
def main_inventory(workers):
 from biotite.structure.io import pdbx
 require_compute(threads=workers,allow_comp1400=True)
 profile=read(PROFILE); pin=digest(PROFILE)
 official=list(csv.DictReader(OFFICIAL.open()))
 ids={r['PDB_ID'] for r in official}
 with gzip.open(ROOT/'summary.csv.gz','rt') as f:rows=list(csv.DictReader(f))
 counts=[]
 def stage(name, rr):
  counts.append(dict(stage=name,instances=len(rr),pdb_entries=len({r['PDB'] for r in rr})))
  print(counts[-1],flush=True);return rr
 rows=stage('current_summary',rows)
 rows=stage('protein_or_peptide_antigen', [r for r in rows if any(x.strip() in ('PROTEIN','PEPTIDE') for x in r['antigen_type'].replace(';','|').replace('/','|').split('|')) and r['antigen_chain']])
 rows=stage('xray_or_cryoem',[r for r in rows if r['method'] in ('X-RAY DIFFRACTION','ELECTRON MICROSCOPY','ELECTRON_MICROSCOPY','XRAY','EM')])
 def resolution(r):
  try:return 0<float(r['resolution'])<=profile['resolution_max_angstrom']
  except (TypeError,ValueError):return False
 rows=stage('resolution_le_3_5_A',[r for r in rows if resolution(r)])
 rows=stage('external_to_all_official_PDBs',[r for r in rows if r['PDB'] not in ids])
 # No deposition-date prefilter: old deposits may be newly released.
 groups={}
 for r in rows:groups.setdefault(pdbid(r),[]).append(r)
 con=sqlite3.connect(ROOT/'candidates.sqlite',timeout=60);con.execute('create table if not exists structures(pdb text primary key,cif_gz blob not null,sha256 text not null,download_utc text not null,url text not null,release_date text,error text)')
 old={x[0] for x in con.execute('select pdb from structures')}
 def fetch(pdb):
  url=f'https://files.rcsb.org/download/{pdb.upper()}.cif.gz'
  for attempt in range(3):
   try:
    response=requests.get(url,timeout=(30,60));response.raise_for_status();payload=response.content;raw=gzip.decompress(payload)
    file=pdbx.CIFFile.read(io.StringIO(raw.decode()))
    category=file.block.get('pdbx_audit_revision_history')
    dates=[] if category is None else [str(x) for x in category['revision_date'].as_array(str)]
    initial=min(dates) if dates else None
    return (pdb,payload,hashlib.sha256(raw).hexdigest(),now(),url,initial,None,hashlib.sha256(payload).hexdigest())
   except Exception as exc:
    if attempt==2:return (pdb,None,None,now(),url,None,repr(exc),None)
 downloads=read(ROOT/'downloads.json')
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for result in pool.map(fetch,sorted(set(groups)-old)):
   pdb,payload,sha,date,url,release,error,packed=result
   downloads.append(dict(pdb=pdb,url=url,retrieved_utc=date,sha256_uncompressed=sha,sha256_downloaded=packed,bytes=0 if payload is None else len(payload),initial_release_date=release,error=error))
   if payload is not None:con.execute('insert into structures values(?,?,?,?,?,?,?)',(pdb,payload,sha,date,url,release,error));con.commit()
   if len(downloads)%20==0:print('downloaded',len(downloads)-1,'/',len(groups),flush=True)
 downloads=[d for d in downloads if 'pdb' not in d or d.get('error')]
 for pdb,payload,sha,date,url,release,error in con.execute('select * from structures'):
  downloads.append(dict(pdb=pdb,url=url,retrieved_utc=date,sha256_uncompressed=sha,sha256_downloaded=hashlib.sha256(payload).hexdigest(),bytes=len(payload),initial_release_date=release,error=error))
 atomic_json(ROOT/'downloads.json',downloads)
 info={p:(d,e) for p,d,e in con.execute('select pdb,release_date,error from structures')}
 cutoff=profile['snapshot_cutoff']
 rows=stage('verified_initial_release_after_'+cutoff,[r for r in rows if info.get(pdbid(r),(None,None))[0] and info[pdbid(r)][0]>cutoff])
 for r in rows:r['pdb_id']=pdbid(r);r['initial_release_date']=info[r['pdb_id']][0]
 atomic_json(ROOT/'candidates.json',rows)
 atomic_json(ROOT/'candidate-funnel.json',dict(stages=counts,download_failed_entries=sorted(set(groups)-set(info)),candidate_inventory_utc=now(),profile_sha256_before=pin,profile_sha256_after=digest(PROFILE),official_csv_sha256=digest(OFFICIAL),snapshot=dict(exact_day_documented=False,last_SAbDab_processing_date=max(r['SABDABupdate'] for r in official),last_SAbDab_deposition_date=max(r['SABDABdepo'] for r in official),publication='2026-10-13',metadata_derived_cutoff=cutoff,source='Inferred snapshot boundary from maximum SABDABupdate=20261008 in whole pinned table; README states October 2026 and Zenodo publication is 2026-10-13; exact author cutoff not separately documented'),slurm_job_id=os.environ['SLURM_JOB_ID']))
 con.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['inventory']);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
 main_inventory(a.workers)
