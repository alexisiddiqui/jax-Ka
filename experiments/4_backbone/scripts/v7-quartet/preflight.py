"""Verify selected config, required native PeSTo and pinned Isambard payloads."""
import argparse,json
from pathlib import Path
from pkabench.runtime import digest
from pkatrain.production_v7 import Pool


def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--pool-config',required=True)
 ap.add_argument('--reuse-inventory',required=True)
 ap.add_argument('--smoke-only',action='store_true',
                 help='Coulson smoke audit only: skip PeSTo, remote reuse and bounded-cache checks; never training-ready')
 a=ap.parse_args()
 pool=Pool(a.pool_config)
 # Check PeSTo first so a pending handoff produces a clear failure, even on Coulson.
 hotspots={'status':'DISABLED FOR COULSON SMOKE ONLY'} if a.smoke_only else pool.check_hotspots()
 if not a.smoke_only:
  for entry in json.loads(Path(a.reuse_inventory).read_text())['entries']:
   p=Path(entry['path'])
   for row in entry['files']:
    f=p/row['name']
    if f.stat().st_size!=row['bytes']:raise ValueError('reused payload size changed: '+str(f))
    if row.get('sha256') and digest(f)!=row['sha256']:raise ValueError('reused payload receipt changed: '+str(f))
 for s,m in pool.manifests.items():
  entry=pool.config['sources'][s]
  if entry.get('packed_aux_manifest_sha256'):
   if digest(Path(pool.resolve(entry['packed_aux']))/'manifest.json')!=entry['packed_aux_manifest_sha256']:raise ValueError('native auxiliary receipt changed: '+s)
  p=Path(m['store'])
  if not a.smoke_only and (p/'bounded-frames.json').exists():raise ValueError('bounded Coulson frame cache cannot be used for training')
  if digest(p/'verification.json')!=m['store_verification_sha256']:raise ValueError('graph receipt changed: '+s)
  for patch in m.get('record_overrides',[]):
   if digest(Path(patch['store'])/'verification.json')!=patch['store_verification_sha256']:raise ValueError('patch receipt changed')
 actual={s:dict(train=len(pool.records(s,'train')),validation=len(pool.records(s,'val'))) for s in pool.manifests}
 if actual!=pool.config['counts']:raise ValueError((actual,pool.config['counts']))
 print(json.dumps(dict(preflight='smoke-only checks passed' if a.smoke_only else 'passed',
                       training_ready=not a.smoke_only,pool=pool.config['name'],counts=actual,hotspots=hotspots)),flush=True)


if __name__=='__main__':main()
