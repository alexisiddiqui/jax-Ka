"""quartet-distill-v1 probe (isolated process, CPU): full AuxEngine objective with the residue quartet at 0.3, distillation off
vs on, on the quartet-rank-v2 synthetic fixture. Prints one JSON line."""
import importlib.util
import json
from pathlib import Path
import sys

src=Path(sys.argv[1]).resolve();root=Path(__file__).resolve().parents[1]
helper=root/"experiments/4_backbone/scripts/quartet-rank/v2/test_quartet2.py"
sys.argv=[str(helper),str(src)]
spec=importlib.util.spec_from_file_location("qd_fixture",helper)
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
import jax
import numpy as np

p=h.recipe();data=h.batch_of(16,seeds=(0,2),B=2)


def run(**kw):
    engine=h.make_engine(p,**kw);(loss,aux),gradient=engine.paired_value_grad(p,*data,h.KEY)
    terms=[float(x) for x in jax.tree.leaves(aux[4])]
    return dict(loss=float(loss),loss_hex=float(loss).hex(),terms=terms,gradient=h.digest_tree(gradient))


out=dict(off=run(quartet_weight=.3),zero=run(quartet_weight=.3,quartet_distill_weight=0.),on=run(quartet_weight=.3,quartet_distill_weight=.5))
print(json.dumps(out),flush=True)
