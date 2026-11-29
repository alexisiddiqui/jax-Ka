"""Checkpoint encoder-gradient calibration on real training records; no updates.

Uses the locally available, byte-pinned PeSTo parity records, not synthetic
oracles or validation structures. The default reference is the full weighted PINDER objective; --joint adds
the pKPDB gradient, using the existing production constructors in RAM. Microbatch gradients are averaged before norms are taken.
"""
import argparse,csv,json,os,sys,time
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(REPO/'experiments/4_backbone/scripts/quartet-rank/v1'))
import cpu_attention
import jax
import jax.numpy as jnp
import zstandard
from pkanet.allres import load
from pkabench.runtime import atomic_json,require_compute,digest
from pkatrain import production_train as pt,production_residue as pr,production_graphs as pg,production_loading as pl
from pkatrain.production_inputs import BackboneTable
from pkatrain.production_gate import DisulfideTable
from pkatrain.gqt_paired_pinder import _load_one
from diagnose import read,ROOT,MODELS


def decode_oracles(path,meta):
    data={}
    with np.load(path) as a:
        for key in a.files:
            if not key.startswith('hot2|'):continue
            cid=key.split('|',1)[1];n=int(np.asarray(a['hot2-dims|'+cid]).ravel()[0]);raw=zstandard.ZstdDecompressor().decompress(a[key].tobytes());at=0;record={}
            for field in meta['fields']:
                dtype=np.dtype(meta['dtypes'][field]);size=n*dtype.itemsize;record[field]=np.frombuffer(raw[at:at+size],dtype).copy();at+=size
            assert at==len(raw);data[cid]=record
    return data


def norm(tree,keys):return float(np.sqrt(sum(np.vdot(np.asarray(x).ravel(),np.asarray(x).ravel()).real for k in keys for x in jax.tree.leaves(tree[k]))))

def pkpdb_batches(count):
    """Read-only native production construction in RAM, never a store build."""
    from pkatrain.production_inputs import _residues,_sequence_index
    from pkatrain.production_sidechains import _pkpdb_atoms
    from pkanet.graph import sidechain_features,SIDECHAIN_ATOMS
    source_root=Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench')
    with (source_root/'training/pool-v4/pkpdb.tsv').open() as f:
        eligible=[r for r in csv.DictReader(f,delimiter='\t') if float(r['min_fraction'])<=.5 and 100<=int(r['n_res'])<=600]
    chosen=[eligible[i]['id'] for i in np.random.default_rng(17).choice(len(eligible),count,replace=False)]
    raw={};features={};sidechains={}
    for cid in chosen:
        raw[cid],_=pg._pkpdb_one(source_root,cid)
        bb,chain,aa=_residues('pkpdb',source_root,cid);bb2,atoms,aa2=_pkpdb_atoms(source_root,cid)
        assert np.array_equal(bb,bb2) and np.array_equal(aa,aa2) and np.array_equal(aa,raw[cid]['nodes'][:,:20].argmax(1))
        features[cid]=np.c_[bb.reshape(len(bb),12),chain,_sequence_index(chain)].astype(np.float32)
        sidechains[cid]=sidechain_features(bb,atoms).astype(np.float16)
    capacity=[max(len(a['nodes']) for a in raw.values()),max(a['neighbors'].shape[1] for a in raw.values()),max(len(a['query_group']) for a in raw.values()),max(len(a['site_type']) for a in raw.values()),max(a['site_neighbors'].shape[1] for a in raw.values())]
    capacity=[int(np.ceil(n/32)*32) for n in capacity]
    source=object.__new__(pl.PkpdbSource);source.store=type('MemoryRaw',(),{'raw':lambda self,cid:raw[cid]})()
    source.by_id={cid:dict(n=len(raw[cid]['nodes'])) for cid in chosen};source.sidechains=lambda cid:features[cid]
    source.mask='train_mask';source.spread=True;source.aux=True;source.weights=True;source.drop_bonded_cys=True
    disulfides=object.__new__(DisulfideTable);disulfides.backbone=lambda cid:features[cid];disulfides.sidechains=lambda cid:sidechains[cid];disulfides.slot=SIDECHAIN_ATOMS.index('SG');source.disulfides=disulfides
    batches=[]
    for cid in chosen:
        data=source._one(dict(id=cid),capacity)
        batches.append((*jax.tree.map(lambda a:jnp.asarray(a[None]),data),jnp.ones(1,bool)))
    return chosen,batches


def run(out,visits,limit,joint=False):
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);began=time.monotonic()
    manifest=read(pg.output(ROOT/'runtime','pinder')/'manifest-v1.json');inventory=read(out/'calibration-inventory.json');parity=Path('/home/coulson/oc/lina4225/_runtime/abdata-v5/parity/parity-ref.npz')
    oracles=decode_oracles(parity,inventory['hotspot_metadata']);selected=sorted([r for r in inventory['rows'] if r['split']=='train' and r['min_fraction']<=.5],key=lambda r:r['id'])
    if limit:selected=selected[:limit]
    assert selected and all(r['split']=='train' for r in selected)
    params,model=load(MODELS/'p6c-control');embed=pt.model_inputs(1,True,'all',0.,True,True,False,model['protocol']['production_variant'])[0]
    engine=pt.AuxEngine(params,1.,.1,'ce','bound','burial',embed,gate_weight=.1,gate_cys_weight=10.,residue_burial=True,
                        residue_edge_weight=.1,residue_burial_siamese=True,within_weight=.3,hotspot_mask='pesto')
    encoder=[k for k in params if not k.startswith('aux_') and k not in ['head','groups','terminus_maps']]
    print(json.dumps(dict(encoder_keys=encoder,training_ids=[r['id'] for r in selected])),flush=True)
    features=BackboneTable(ROOT/'runtime','pinder');table=pr.ResidueTable(ROOT/'runtime');plan=read(ROOT/'work/assembly.json')['selected_source'];stores={};raws={}
    source=object.__new__(pl.AuxPinderSource);source.residues=table;source.by_id={r['id']:r for r in selected};source.sample_edges=True;source._visits={}
    source.decoy_retype=False;source.within_sample='drsa';source.strata=None;source.edge_topk_cap=64
    source.hotspot=(pr.MemoryHotspotStore(oracles),'pesto',.5,0.,'one',.5);source.disulfides=DisulfideTable(ROOT/'runtime','pinder');source.drop_bonded_cys=True
    for row in selected:
        cid=row['id'];path=Path(plan[cid])
        if path not in stores:stores[path]=pg.ProductionStore(path/'store-v2')
        raws[cid]=stores[path].raw(cid);r=table.row(cid)
        assert np.allclose(oracles[cid]['rsa_free'],r['rsa'][:,1],equal_nan=True),cid
        assert np.array_equal(oracles[cid]['chain'],r['chain']),cid
    capacity=[max(len(raw['nodes']) for raw in raws.values()),max(raw['neighbors'].shape[1] for raw in raws.values()),
              max(len(raw['query_group']) for raw in raws.values()),max(len(raw['site_type']) for raw in raws.values()),max(raw['site_neighbors'].shape[1] for raw in raws.values())]
    capacity=[int(np.ceil(n/32)*32) for n in capacity];norms=pl.normalization(manifest,.5)
    def batch(row):
        cid=row['id'];raw=raws[cid];g,target,mask,*_=_load_one(raw,row,capacity,norms)
        f=features(cid);padded=np.zeros((capacity[0],f.shape[1]),np.float32);padded[:len(f)]=f
        g['nodes']=np.concatenate((g['nodes'],np.broadcast_to(padded,(2,*padded.shape))),axis=-1)
        g,mask=source._cys(g,raw,cid,capacity[0],mask,True);g=source._residue(g,cid,capacity[0]);g=pl.spread_padding(g)
        q=capacity[2];rsa=np.full(q,-1.,np.float32);rsa[:len(raw['rsa_free'])]=np.nan_to_num(raw['rsa_free'],nan=-1)
        contacts=np.zeros(q,np.float32)  # burial-only residue objective does not read the site interface table
        return (jax.tree.map(lambda v:jnp.asarray(v[None]),g),jnp.asarray(target[None]),jnp.asarray(mask[None]),jnp.asarray(rsa[None]),jnp.asarray(contacts[None]),jnp.ones(1,bool))
    def spectral(p,graphs,targets,mask,rsa,contacts,valid,key):
        graphs_free=jax.tree.map(lambda x:x[:,1],graphs);keys=jax.random.split(key,graphs['nodes'].shape[0])
        z=jax.vmap(lambda g,k:pr.residue_embedding(p,embed(p,g,key=k,dropout_rate=.1)[0],g['nodes'].shape[0]))(graphs_free,keys)
        return pr.topk_terms(p,z,z,graphs['topk_a'][:,1],graphs['topk_b'][:,1],graphs['topk_mask'][:,1],graphs['topk_crystal'][:,1],valid,'crystal',4)[0]
    new=jax.jit(jax.value_and_grad(spectral));records=[];micro=[]
    pk_ids,pk_batches=pkpdb_batches(len(selected)) if joint else ([],[])
    for visit in range(visits):
        current_gradient=None;topk_gradient=None;lv=lt=0.
        for i,row in enumerate(selected):
            data=batch(row);key=jax.random.fold_in(jax.random.PRNGKey(17+visit),i);(value,_),g=engine.paired_value_grad(params,*data,key);term,tg=new(params,*data,key)
            g=jax.tree.map(np.asarray,g);tg=jax.tree.map(np.asarray,tg)
            current_gradient=g if current_gradient is None else jax.tree.map(np.add,current_gradient,g)
            topk_gradient=tg if topk_gradient is None else jax.tree.map(np.add,topk_gradient,tg)
            lv+=float(value);lt+=float(term);micro.append(dict(visit=visit,id=row['id'],objective=float(value),spectral=float(term),mask_visit=bool(np.asarray(data[0]['mask_side'])[0,1]!=-1)))
            print(json.dumps(dict(visit=visit,done=i+1,total=len(selected),seconds=time.monotonic()-began)),flush=True)
        n=len(selected);current_gradient=jax.tree.map(lambda x:x/n,current_gradient);topk_gradient=jax.tree.map(lambda x:x/n,topk_gradient)
        paired_norm=norm(current_gradient,encoder);pk_value=0.;pk_gradient=None
        for i,data in enumerate(pk_batches):
            key=jax.random.fold_in(jax.random.PRNGKey(10017+visit),i);value,g=engine.pkpdb_value_grad(params,*data,key);g=jax.tree.map(np.asarray,g)
            pk_gradient=g if pk_gradient is None else jax.tree.map(np.add,pk_gradient,g);pk_value+=float(value)
        if pk_gradient is not None:
            pk_gradient=jax.tree.map(lambda x:x/len(pk_batches),pk_gradient);current_gradient=jax.tree.map(np.add,current_gradient,pk_gradient)
        old_norm=norm(current_gradient,encoder);new_norm=norm(topk_gradient,encoder);ratio=new_norm/old_norm
        records.append(dict(visit=visit,complexes=n,current_objective=lv/n+pk_value/max(len(pk_batches),1),topk_term=lt/n,pinder_encoder_gradient_norm=paired_norm,
            pkpdb_encoder_gradient_norm=norm(pk_gradient,encoder) if pk_gradient is not None else None,current_encoder_gradient_norm=old_norm,unweighted_topk_encoder_gradient_norm=new_norm,ratio_unweighted=ratio,weight_for_5pct=.05/ratio))
    ratio=float(np.median([r['ratio_unweighted'] for r in records]));weight=.05/ratio
    for r in records:r['ratio_at_proposed_weight']=weight*r['ratio_unweighted']
    atomic_json(out/('gradient-calibration-joint.json' if joint else 'gradient-calibration.json'),dict(records=records,microbatches=micro,encoder_keys=encoder,proposed_weight=weight,median_unweighted_ratio=ratio,
        target_fraction=.05,capacity=capacity,training_ids=[r['id'] for r in selected],checkpoint_params_sha256=model['params_sha256'],oracle_source=str(parity),oracle_sha256=digest(parity),
        pkpdb_training_ids=pk_ids,
        reference=('Full joint PINDER+pKPDB objective; pKPDB examples from fraction-0.5 train membership, size 100-600; native graphs read-only in RAM using existing production functions. ' if joint else 'PINDER objective only. ')+
        'PINDER state+paired pKa, residue Siamese burial, gate .1, edge .1, within .3; dropout .1; real PeSTo; quartets=0. Eight locally available fraction-0.5 PINDER training examples (if unlimited), three fixed visit minibatches, accumulated in one-complex microbatches before norms. No parameter updates.',seconds=time.monotonic()-began))
    print(json.dumps(dict(records=records,weight=weight)),flush=True)
    for store in stores.values():store.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--visits',type=int,default=3);p.add_argument('--limit',type=int,default=0);p.add_argument('--joint',action='store_true');a=p.parse_args();run(Path(a.out),a.visits,a.limit,a.joint)
