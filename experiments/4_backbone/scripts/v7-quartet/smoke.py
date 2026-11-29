"""Two native joint optimizer steps per arm; no epoch/training run or checkpoints."""
import argparse,json,os
from pathlib import Path
from collections import Counter
import cpu_attention
import numpy as np
import jax
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain import production_v7 as v7,production_residue as pr

ap=argparse.ArgumentParser();ap.add_argument('--pool-config',required=True);ap.add_argument('--arm',required=True,choices=v7.ARMS);ap.add_argument('--ids',required=True);ap.add_argument('--output',required=True);ap.add_argument('--skip-sabdab-hotspot-smoke-only',action='store_true');a=ap.parse_args()
require_compute(threads=16,allow_comp1400=True)
pool=v7.Pool(a.pool_config);ids=v7.read(a.ids);qw,cw=v7.ARMS[a.arm]
if a.skip_sabdab_hotspot_smoke_only:
 # Explicitly bounded two-step CPU smoke: real native PeSTo is checked on Isambard.
 if jax.default_backend()!='cpu':raise ValueError('smoke-only hotspot override is CPU-only')
 entry=pool.config['sources']['sabdab']
 entry.pop('hotspot',None);entry.pop('extra_hotspot',None);entry['require_hotspot']=False
else:pool.check_hotspots()
source=v7.MixedPaired(pool,True,128 if qw else 0,within=v7.within_target(a.arm));pk=v7.pk_source(pool,True)
p,engine,_,_=v7.model(17,a.arm);state=engine.optimizer.init(p)
result=dict(arm=a.arm,parameters=v7.pt.parameter_count(p),steps=[],native_sources=['pinder','pkpdb','sabdab'],training_run=False,pool_config_sha256=digest(a.pool_config),
            sabdab_hotspot_check='DISABLED FOR COULSON SMOKE ONLY; legacy random fallback' if a.skip_sabdab_hotspot_smoke_only else 'native PeSTo required')
try:
 pair,pkplans,regroup=pool.plans(17,1,True)
 visits=Counter(c for b in pair for c in b)
 expected=Counter(c for c,r in pool.rows.items() if r['split']=='train' and r['min_fraction']<=.5+1e-12)
 assert visits==expected
 result['mixing']=dict(counts={s:sum(c.startswith(s+':') for c in visits) for s in pool.paired},regroup=regroup,exact_once=True,pkpdb_continuing_stream=True)
 # This bounded batch is chosen from the approved membership, with eight guarded
 # Ab/Ag units; report the whole-epoch grouping separately above.
 assert sum(pool.meta[c][0]==2 for c in ids['paired'])>=8
 source.manifest['capacities']=source.policy.capacities([pool.rows[c] for c in ids['paired']])
 pk.manifest['capacities']=pk.policy.capacities([pk.by_id[c] for c in ids['pkpdb']])
 for number in (1,2):
  before=jax.tree.map(np.asarray,p)
  p,state,v=v7.update(pool,source,pk,p,state,engine,ids['paired'],ids['pkpdb'],17,1,number,v7.pt.lr_scale(16)*1e-3)
  changed=any(not np.array_equal(x,y) for x,y in zip(jax.tree.leaves(before),jax.tree.leaves(p)))
  assert changed
  if qw:assert v['terms'][v7.pt.QUARTET_SLOT]>0
  if cw:
   assert v['terms'][v7.pt.CHAIN_SLOT]>0
   assert v['chain']['drawn'][2]>0
  v['parameters_updated']=changed;result['steps'].append(v)
  atomic_json(a.output,result);print(a.arm,number,v['total'],v['chain']['drawn'],flush=True)
 result['passed']=True;atomic_json(a.output,result)
finally:source.close();pk.close()
