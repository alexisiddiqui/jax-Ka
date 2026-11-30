"""Frozen full-objective values and every gradient: no optimizer updates."""
import argparse,importlib.util,json,os,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--reference',action='store_true');p.add_argument('--double-only',action='store_true');p.add_argument('--signed-only',action='store_true');p.add_argument('--plain-only',action='store_true');args=p.parse_args();out=Path(args.out);repo=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(repo/'src'))
if args.reference:
    import pkatrain
    for name in ['production_residue','production_loading','production_train']:
        spec=importlib.util.spec_from_file_location('pkatrain.'+name,out/'before'/f'{name}.py');mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;setattr(pkatrain,name,mod);spec.loader.exec_module(mod)
helper=repo/'experiments/4_backbone/scripts/quartet-rank/v2/test_quartet2.py';sys.argv=[str(helper),str(repo/'src')];spec=importlib.util.spec_from_file_location('stage3_fixture',helper);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
import jax
import jax.numpy as jnp
import numpy as np
from pkabench.runtime import require_compute,atomic_json
require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
params=h.recipe();data=h.batch_of(0,seeds=(0,2),B=2);graphs=dict(data[0]);cap=4;idx=np.tile(np.arange(cap,dtype=np.int32),(2,2,1))
graphs.update(topk_a=jnp.asarray(idx),topk_b=jnp.asarray(idx+24),topk_mask=jnp.ones((2,2,cap,cap),bool),topk_crystal=jnp.asarray(np.tile(np.diag([1.,.7,.4,.1]).astype(np.float32),(2,2,1,1))))
with_fields=(graphs,*data[1:]);result={}
def run(inputs,**kw):
    engine=h.make_engine(params,**kw);(v,aux),g=engine.paired_value_grad(params,*inputs,h.KEY)
    assert np.isfinite(v) and all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(g))
    return dict(loss=float(v).hex(),aux=h.hexs(aux),gradient=h.digest_tree(g))
if args.plain_only:
    plain=run(data);atomic_json(out/('objective-plain-reference.json' if args.reference else 'objective-plain-current.json'),plain)
    print(json.dumps(dict(reference=args.reference,plain_objective_recorded=True,optimizer_updates=0)),flush=True);sys.exit(0)
if args.signed_only:
    plain=run(data);zero=run(with_fields,edge_topk_weight=0.,edge_topk_centre='signed')
    signed=run(with_fields,edge_topk_weight=.26,edge_topk_target='crystal',edge_topk_k=1,edge_topk_cap=4,edge_topk_centre='signed')
    assert plain==zero and plain['gradient']!=signed['gradient']
    baseline=json.loads((out/'objective-plain-reference.json').read_text());assert plain==baseline
    atomic_json(out/'objective-signed.json',dict(plain=plain,weight_zero=zero,signed=signed,optimizer_updates=0))
    print(json.dumps(dict(signed_full_objective_and_gradients_finite=True,weight_zero_bit_identical=True,pre_stage5_plain_bit_identical=True,optimizer_updates=0)),flush=True);sys.exit(0)
if args.double_only:
    double=run(with_fields,edge_topk_weight=.03,edge_topk_target='crystal',edge_topk_k=1,edge_topk_cap=4,edge_topk_centre='double')
    assert double['gradient']!=json.loads((out/'objective-current.json').read_text())['plain']['gradient']
    atomic_json(out/'objective-double-final.json',double);print(json.dumps(dict(double_full_objective_and_gradients_finite=True,optimizer_updates=0)),flush=True);sys.exit(0)
result['plain']=run(data);result['zero_fields']=run(with_fields,edge_topk_weight=0.)
for target in ['crystal','bound']:
    for k in [1,4]:
        kw=dict(edge_topk_weight=.03,edge_topk_target=target,edge_topk_k=k,edge_topk_cap=4)
        result[f'{target}-k{k}']=run(with_fields,**kw)
        if not args.reference:assert result[f'{target}-k{k}']==run(with_fields,**kw,edge_topk_centre='global')
if not args.reference:
    # The merged trainer reserves aux slot 23 for quartet distillation, so top-k moved from 23 to 24-25.
    # Normalise: the only allowed difference is one extra zero aux leaf at the same position in every top-k case.
    baseline=json.loads((out/'objective-reference.json').read_text());assert result.keys()==baseline.keys(),'case set changed';gap=set()
    for case,cur in result.items():
        ref=baseline[case];assert {**cur,'aux':None}=={**ref,'aux':None},f'{case}: loss/gradient regression'
        if cur['aux']==ref['aux']:continue
        a,b=cur['aux'],ref['aux'];assert len(a)==len(b)+1,f'{case}: aux layout changed'
        i=next(j for j in range(len(b)) if a[j]!=b[j]) if a[:len(b)]!=b else len(b)
        assert float.fromhex(a[i])==0. and a[:i]+a[i+1:]==b,f'{case}: aux regression beyond the reserved distill slot';gap.add(i)
    assert len(gap)<=1,'reserved slot position differs between cases'
    double=run(with_fields,edge_topk_weight=.03,edge_topk_target='crystal',edge_topk_k=1,edge_topk_cap=4,edge_topk_centre='double');assert double['gradient']!=result['plain']['gradient']
    atomic_json(out/'objective-double.json',double)
atomic_json(out/('objective-reference.json' if args.reference else 'objective-current.json'),result)
print(json.dumps(dict(reference=args.reference,cases=len(result),full_gradients='byte-identical' if not args.reference else 'recorded',optimizer_updates=0)),flush=True)
