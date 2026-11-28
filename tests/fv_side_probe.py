"""Isolated-process full-objective parity against main; CPU value/gradient probes only."""
import importlib.util
import json
from pathlib import Path
import sys

src=Path(sys.argv[1]).resolve();root=Path(__file__).resolve().parents[1]
helper=root/'experiments/4_backbone/scripts/quartet-rank/v2/test_quartet2.py'
sys.argv=[str(helper),str(src)]
spec=importlib.util.spec_from_file_location('fv_quartet_fixture',helper)
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
import jax
import jax.numpy as jnp
import numpy as np

p=h.recipe();plain=h.batch_of(0,seeds=(0,2),B=2);quads=h.batch_of(16,seeds=(0,2),B=2)


def value(data,**kw):
    engine=h.make_engine(p,**kw);(loss,aux),gradient=engine.paired_value_grad(p,*data,h.KEY)
    return dict(loss=float(loss).hex(),aux=h.hexs(aux),gradient=h.digest_tree(gradient))


def add_sides(data):
    g=data[0];side=np.asarray(g['nodes'][...,-2],np.int32)
    return ({**g,'residue_side':jnp.asarray(side)},*data[1:])


out=dict(base=value(plain))
out['zero_with_side_and_quartet_fields']=value(add_sides(quads),quartet_weight=0.,chain_quartet_weight=0.)
role=jnp.zeros(2,jnp.int32);q=jnp.array([[0,1,2,1]],jnp.int32)
active=({**quads[0],'chain_role':role,'chain_quartet':q},*quads[1:])
out['quartets_on']=value(active,quartet_weight=.3,chain_quartet_weight=.2)
out['quartets_on_with_physical_sides']=value(add_sides(active),quartet_weight=.3,chain_quartet_weight=.2)
print(json.dumps(out),flush=True)
