import csv, gzip, io, json, hashlib, os, datetime
from pathlib import Path
import requests
from pkabench.runtime import require_compute
require_compute(threads=1,allow_comp1400=True)
r=Path.home()/'_runtime/sabdab-v7-hardtest-v1'
p=Path.home()/'_runtime/sabdab-v7-overlap-v1/inputs/metadata/splits_final'
rows=list(csv.DictReader((p/'abag_split.csv').open()))
print('official',len(rows),'unique pdb',len({x['PDB_ID'] for x in rows}),flush=True)
for col in ['PDBdepo','SABDABdepo','SABDABupdate']:
 print(col, min(x[col] for x in rows), max(x[col] for x in rows),flush=True)
u='https://sabdab.opig.stats.ox.ac.uk/api/download/all-summary'
a=requests.get(u,timeout=120);a.raise_for_status()
raw=a.content
(r/'summary.csv.gz').write_bytes(gzip.compress(raw,mtime=0))
receipt=dict(url=u,retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),packed_sha256=hashlib.sha256((r/'summary.csv.gz').read_bytes()).hexdigest(),headers=dict(a.headers))
(r/'downloads.json').write_text(json.dumps([receipt],indent=2)+'\n')
data=list(csv.DictReader(io.StringIO(raw.decode())))
print('summary rows',len(data),'columns',list(data[0]),flush=True)
for x in data[:2]:print(json.dumps(x),flush=True)
print('date sample',[(k,max(str(x[k]) for x in data)) for k in data[0] if 'date' in k.lower() or 'release' in k.lower()],flush=True)
