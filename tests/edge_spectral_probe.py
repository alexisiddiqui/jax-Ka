"""Isolated full-objective probe against 22cb321; no parameter updates."""
import importlib.util
import json
from pathlib import Path
import sys
src=Path(sys.argv[1]).resolve();root=Path(__file__).resolve().parents[1]
helper=root/'experiments/4_backbone/scripts/quartet-rank/v2/test_quartet2.py'
sys.argv=[str(helper),str(src)]
spec=importlib.util.spec_from_file_location('edge_fixture',helper);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
import jax
import jax.numpy as jnp
import numpy as np

p=h.recipe();data=h.batch_of(0,seeds=(0,2),B=2)
def result(data,**kw):
    engine=h.make_engine(p,**kw);(value,aux),gradient=engine.paired_value_grad(p,*data,h.KEY)
    return dict(loss=float(value).hex(),aux=h.hexs(aux),gradient=h.digest_tree(gradient))

graphs=dict(data[0]);cap=4
idx=np.tile(np.arange(cap,dtype=np.int32),(2,2,1))
graphs.update(topk_a=jnp.asarray(idx),topk_b=jnp.asarray(idx+24),
    topk_mask=jnp.ones((2,2,cap,cap),bool),
    topk_crystal=jnp.asarray(np.tile(np.diag([1.,.7,.4,.1]).astype(np.float32),(2,2,1,1))))
with_fields=(graphs,*data[1:]);out=dict(plain=result(data),fields=result(with_fields))
if hasattr(h.pr,'topk_terms'):
    out['zero_fields']=result(with_fields,edge_topk_weight=0.,edge_topk_target='bound',edge_topk_k=1,edge_topk_cap=4)
    out['active']={}
    for target in ['crystal','bound']:
        engine=h.make_engine(p,edge_topk_weight=.03,edge_topk_target=target,edge_topk_k=1,edge_topk_cap=4)
        (v,aux),g=engine.paired_value_grad(p,*with_fields,h.KEY)
        term=float(aux[4][h.pr.TOPK_SLOT]);coverage=float(aux[4][h.pr.TOPK_SLOT+1])
        assert np.isfinite(v) and abs(float(v)-float.fromhex(out['plain']['loss'])-.03*term)<2e-5
        grad=jax.grad(lambda pp:engine._paired_objective(pp,*with_fields,h.KEY)[1][4][h.pr.TOPK_SLOT])(p)
        norm=float(jnp.sqrt(sum(jnp.sum(x*x) for x in jax.tree.leaves(grad))))
        encoder=float(jnp.sqrt(sum(jnp.sum(x*x) for k,tree in grad.items() if k!='aux_redge' for x in jax.tree.leaves(tree))))
        assert np.isfinite(norm) and norm>0 and encoder>0 and coverage==1
        out['active'][target]=dict(loss=term,coverage=coverage,gradient_norm=norm,encoder_gradient_norm=encoder,gradient_nonzero=True)
    ordinary=h.make_engine(p,within_weight=0.,hotspot_mask=None)
    standalone=h.make_engine(p,within_weight=0.,hotspot_mask=None,edge_topk_weight=.03,edge_topk_k=1,edge_topk_cap=4)
    (a,_),_=ordinary.paired_value_grad(p,*with_fields,h.KEY)
    (b,aux),g=standalone.paired_value_grad(p,*with_fields,h.KEY)
    assert abs(float(b-a)-.03*float(aux[4][h.pr.TOPK_SLOT]))<2e-5
    out['standalone_without_within']=True
print(json.dumps(out),flush=True)
