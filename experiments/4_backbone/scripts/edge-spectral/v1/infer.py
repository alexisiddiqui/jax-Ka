"""Frozen exported edge tokens, using verified v6c blocks and production loaders.

No preparation, downloads, store changes or parameter updates. One packed token
file per worker. Uses the same CPU attention reference as score_masked2.py.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('GQT_PARAMETER_SCALING','1')
REPO=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(REPO/'experiments/4_backbone/scripts/quartet-rank/v1'))
import cpu_attention  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from pkanet.allres import load,embedding_function
from pkanet.model import norm
from pkabench.runtime import atomic_json,require_compute
from pkatrain import production_graphs as pg
from pkatrain.gqt_paired_pinder import _load_one
from pkatrain.production_inputs import BackboneTable
from pkatrain.production_residue import ResidueTable


class NativeInputs:
    """Read-only native paired graphs, shared by frozen-token diagnostics."""
    def __init__(self,root):
        self.root=Path(root);self.plan=json.loads((self.root/'work/assembly.json').read_text())['selected_source']
        self.manifest=json.loads((pg.output(self.root/'runtime','pinder')/'manifest-v1.json').read_text())
        self.features=BackboneTable(self.root/'runtime','pinder');self.residues=ResidueTable(self.root/'runtime');self.stores={}

    def graph(self,row):
        cid=row['id'];source=Path(self.plan[cid])
        if source not in self.stores:self.stores[source]=pg.ProductionStore(source/'store-v2')
        raw=self.stores[source].raw(cid);n=len(raw['nodes']);r=self.residues.row(cid)
        dims=[n,raw['neighbors'].shape[1],len(raw['query_group']),len(raw['site_type']),raw['site_neighbors'].shape[1]]
        meta=dict(zip(['n','k','q','s','sk'],dims),id=cid,residue_side=r['side'].tolist())
        bucket=next(b for b in self.manifest['bucket_policy']['bounds'] if n<=b);cap=self.manifest['capacities'][str(bucket)]
        g=_load_one(raw,meta,cap,dict(burial=1.,interface=1.))[0]
        f=self.features(cid);padded=np.zeros((cap[0],f.shape[1]),np.float32);padded[:n]=f
        g['nodes']=np.concatenate((g['nodes'],np.broadcast_to(padded,(2,*padded.shape))),axis=-1)
        return g,raw,r

    def close(self):
        for store in self.stores.values():store.close()


def edge_grid_function(info):
    """Unmasked free graph -> raw grid logits; no dropout or parameter updates."""
    from pkatrain.production_residue import pair_logits
    embed=embedding_function(info)
    def forward(p,g,a,b):
        z=norm(p['aux_redge']['norm'],embed(p,g)[0][:g['nodes'].shape[0]])
        return pair_logits(p,z,jnp.repeat(a,len(b)),jnp.tile(b,len(a))).reshape(len(a),len(b))
    return jax.jit(forward)


def main(out,task,tasks,limit):
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']))
    out=Path(out);root=Path('/home/coulson/oc/lina4225/_runtime/abdata-v6c')
    cov=json.loads((out/'coverage-inventory.json').read_text())
    def rows(name):
        with (root/'pool'/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))
    val=rows('pinder-val.tsv');train=[r for r in rows('pinder.tsv') if r['id'] in set(cov['train_covered'])]
    selected=val+train;selected=selected[task::tasks]
    if limit:selected=selected[:limit]
    inputs=NativeInputs(root);params={};infos={}
    models=Path('/home/coulson/oc/lina4225/fv-units-inbox/edge-spectral')
    for name in ['p6c-control','p5-control']:params[name],infos[name]=load(models/name)
    embed=embedding_function(infos['p6c-control'])
    def one(p,g):return norm(p['aux_redge']['norm'],embed(p,g)[0][:g['nodes'].shape[0]])
    fn=jax.jit(jax.vmap(one,in_axes=(None,0)))
    arrays={};records=[];start=time.monotonic()
    for index,row in enumerate(selected):
        cid=row['id'];g,raw,r=inputs.graph(row);n=len(raw['nodes']);split='val' if row in val else 'train'
        g=jax.tree.map(jnp.asarray,g)
        names=['p6c-control','p5-control'] if split=='val' else ['p6c-control']
        for name in names:
            z=np.asarray(fn(params[name],g))[:,:n]
            if not np.isfinite(z).all():raise FloatingPointError(cid)
            arrays[f'{index}/{name}']=z.astype(np.float32)
        arrays[f'{index}/aa']=np.asarray(raw['nodes'][:,:20],np.float32)
        records.append(dict(id=cid,key=index,split=split,n=n,stratum=row['stratum'],Fv=row.get('unit')=='Fv'))
        if (index+1)%5==0:print(json.dumps(dict(task=task,done=index+1,total=len(selected),seconds=time.monotonic()-start)),flush=True)
    dest=out/'tokens';dest.mkdir(exist_ok=True)
    with (dest/f'part-{task:03d}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    atomic_json(dest/f'part-{task:03d}.json',dict(records=records,seconds=time.monotonic()-start,models={k:v['params_sha256'] for k,v in infos.items()},unmasked=True,branches=['bound','free']))
    inputs.close()
    print(json.dumps(dict(task=task,complete=len(records),seconds=time.monotonic()-start)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--task',type=int,default=0);p.add_argument('--tasks',type=int,default=1);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();main(a.out,a.task,a.tasks,a.limit)
