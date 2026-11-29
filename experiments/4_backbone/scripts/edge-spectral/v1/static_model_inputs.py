"""Package frozen FREE token rows and native per-unit CA geometry; no inference/training."""
import argparse,os
from pathlib import Path
import numpy as np
from pkanet.allres import load
from pkatrain.production_inputs import BackboneTable
from pkatrain import production_residue as pr
from pkabench.runtime import atomic_json,require_compute
from diagnose import read,ROOT,MODELS,jax_to_numpy
from residue_centres import covered_tokens


def main(root,out):
    info=read(out/'surfaces.json');ids={r['cid'] for r in info['units']};tokens,_=covered_tokens(root,ids);p,m=load(MODELS/'p6c-control');head=jax_to_numpy(p['aux_redge']);table=pr.ResidueTable(ROOT/'runtime');bb=BackboneTable(ROOT/'runtime','pinder');arrays={}
    for name,layer in head.items():
        if isinstance(layer,dict):
            for field,a in layer.items():arrays[f'head/{name}/{field}']=a
    for row in info['units']:
        cid=row['cid'];k=row['key'];r=table.row(cid);selected=np.flatnonzero(pr.interaction_sides(r)==row['side'])
        arrays[f'{k}/z']=tokens[cid]['p6c-control'][1];arrays[f'{k}/CA']=bb(cid)[selected,3:6]
    with (out/'model-inputs.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    atomic_json(out/'model-inputs.json',dict(checkpoint_sha256=m['params_sha256'],branch='clean unmasked FREE, aux_redge-normalised frozen token rows from stage1',units=len(info['units']),inference=False,training=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);main(Path(a.root),Path(a.out))
