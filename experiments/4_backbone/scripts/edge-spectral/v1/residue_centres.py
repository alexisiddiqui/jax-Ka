"""Stage-1b residue-centred target LOOKUP and frozen ridge; no patch extraction."""
import argparse,json,os,zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pkabench.runtime import atomic_json,require_compute,digest
from pkatrain import production_residue as pr
from pkatrain.production_sidechains import _pinder_atoms
from pkanet.graph import SIDECHAIN_ATOMS
from jaxpropka.parameters import AA_TO_INDEX
from sanity import orientations
from diagnose import read,serialisable,ROOT

SOURCE=Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench')


def residue_centroids(backbone,atoms,identity):
    """Exact deposited heavy-atom centroids, excluding CB except for Ala."""
    points=np.full((len(atoms),3),np.nan,float);causes=[]
    for i,(row,aa) in enumerate(zip(atoms,identity)):
        names=['CA'] if aa==AA_TO_INDEX['G'] else ['CB'] if aa==AA_TO_INDEX['A'] else list(SIDECHAIN_ATOMS[1:])
        xyz=[row[name] for name in names if name in row and np.isfinite(row[name]).all()]
        if xyz:points[i]=np.mean(xyz,axis=0);causes.append(None)
        else:causes.append('missing_CA' if aa==AA_TO_INDEX['G'] else 'missing_CB' if aa==AA_TO_INDEX['A'] else 'no_heavy_atoms_beyond_CB')
    return points,causes


def deposited_centroids(cid):
    bb,atoms,identity=_pinder_atoms(SOURCE,cid);points,causes=residue_centroids(bb,atoms,identity)
    return cid,points,causes,identity


def nearest_centres(vertices,points):
    """Nearest own-unit vertex, breaking exact distance ties by vertex id."""
    if not len(vertices):return np.full(len(points),np.inf),np.full(len(points),-1,int)
    tree=cKDTree(vertices);d,idx=tree.query(points,k=1)
    for i,(p,r) in enumerate(zip(points,d)):
        possible=tree.query_ball_point(p,r+1e-8)
        tied=[j for j in possible if abs(np.linalg.norm(vertices[j]-p)-r)<=1e-8]
        if tied:idx[i]=min(tied)
    return d,np.asarray(idx,int)


def covered_tokens(root,ids):
    tokens={};meta={}
    for task in range(16):
        path=root/'tokens'/f'part-{task:03d}';info=read(path.with_suffix('.json'))
        chosen=[r for r in info['records'] if r['id'] in ids]
        if not chosen:continue
        with np.load(path.with_suffix('.npz')) as a:
            for r in chosen:
                k=r['key'];tokens[r['id']]={name:a[f'{k}/{name}'].copy() for name in ['aa','p6c-control']};meta[r['id']]=r
    assert set(tokens)==set(ids)
    return tokens,meta


def lookup(root,out,workers):
    inventory=read(root/'coverage-inventory.json');ids={r['id'] for r in inventory['val'] if r['covered']}|set(inventory['train_covered'])
    tokens,meta=covered_tokens(root,ids);centroids={};causes={}
    with ProcessPoolExecutor(workers) as pool:
        for cid,points,reason,aa in pool.map(deposited_centroids,sorted(ids)):
            assert np.array_equal(aa,tokens[cid]['aa'].argmax(1)),cid
            centroids[cid]=points;causes[cid]=reason
    from pkatrain.masif_store import MaSIFStore
    store=MaSIFStore(inventory['source']);table=pr.ResidueTable(ROOT/'runtime');arrays={};records=[];by={}
    for k,cid in enumerate(sorted(ids)):
        n=meta[cid]['n'];r=table.row(cid);mask=np.nan_to_num(r['rsa'][:,1],nan=0)>=.1
        by[cid]=dict(key=k,id=cid,**{name:meta[cid][name] for name in ['split','n','stratum','Fv']},surface=int(mask.sum()),units=[])
        arrays[f'{k}/target']=np.full((n,2,80),np.nan,np.float32);arrays[f'{k}/vertex']=np.full(n,-1,np.int32)
        arrays[f'{k}/distance']=np.full(n,np.nan,np.float32);arrays[f'{k}/centroid']=centroids[cid].astype(np.float32)
        arrays[f'{k}/centre_owner']=np.full(n,-1,np.int32)
    for row,regen in orientations(root):
        cid=row['cid'];r=table.row(cid);entry=by[cid];k=entry['key'];raw=store.store.raw(row['id'])['arrays']
        idx=raw['canonical_residue_ids'];surface=np.nan_to_num(r['rsa'][idx,1],nan=0)>=.1
        chosen=idx[surface&np.isfinite(centroids[cid][idx]).all(1)]
        d,v=nearest_centres(raw['vertices'],centroids[cid][chosen]);valid=v>=0;chosen=chosen[valid];d=d[valid];v=v[valid]
        assert np.all(arrays[f'{k}/vertex'][chosen]<0)
        arrays[f'{k}/target'][chosen]=np.stack([regen['straight'][v],regen['flipped'][v]],axis=1)
        arrays[f'{k}/vertex'][chosen]=v;arrays[f'{k}/distance'][chosen]=d;arrays[f'{k}/centre_owner'][chosen]=regen['owner'][v]
        entry['units'].append(dict(id=row['id'],canonical_residues=len(idx),lookups=len(chosen)))
    for cid,entry in by.items():
        k=entry['key'];r=table.row(cid);surface=np.nan_to_num(r['rsa'][:,1],nan=0)>=.1;valid=arrays[f'{k}/vertex']>=0
        entry['lookups']=int(valid.sum());entry['missing']=int(np.sum(surface&~valid));entry['missing_causes']=dict(Counter(causes[cid][i] or 'no_mesh_vertex' for i in np.flatnonzero(surface&~valid)))
        entry['same_owner']=int(np.sum(arrays[f'{k}/centre_owner'][valid]==np.flatnonzero(valid)))
        records.append(entry)
    with (out/'residue-centred.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    summary={}
    for split in ['train','val']:
        selected=[r for r in records if r['split']==split];d=np.concatenate([arrays[f"{r['key']}/distance"][arrays[f"{r['key']}/vertex"]>=0] for r in selected])
        summary[split]=dict(records=len(selected),surface=sum(r['surface'] for r in selected),lookups=len(d),missing=sum(r['missing'] for r in selected),
            missing_causes=dict(sum((Counter(r['missing_causes']) for r in selected),Counter())),distance_A=dict(zip(['min','p25','median','p75','p90','p95','p99','max'],np.quantile(d,[0,.25,.5,.75,.9,.95,.99,1]).tolist())),
            same_owner_fraction=sum(r['same_owner'] for r in selected)/len(d))
    atomic_json(out/'residue-centred.json',dict(records=records,summary=summary,source=str(root/'orientations'),
        rule='Nearest own-unit mesh vertex to deposited centroid: heavy atoms beyond CB, CA for Gly, CB for Ala; one existing 12A patch descriptor, both orientations at the same vertex; no descriptor computation'))
    store.close();print(json.dumps(summary),flush=True)


def r2_metrics(ids,targets,predictions):
    y=np.concatenate([targets[c][np.isfinite(targets[c]).all((1,2))] for c in ids]);p=np.concatenate([predictions[c][np.isfinite(targets[c]).all((1,2))] for c in ids])
    sse=np.square(y-p).sum(0);sst=np.square(y-y.mean(0)).sum(0);r2=1-sse/np.maximum(sst,1e-12)
    cosine=np.sum(y*p,axis=-1)/(np.maximum(np.linalg.norm(y,axis=-1)*np.linalg.norm(p,axis=-1),1e-12))
    return dict(residues=len(y),R2_per_dim=r2.tolist(),mean_R2=r2.mean(1).tolist(),mean_cosine=cosine.mean(0).tolist())


def ridge(root,out):
    info=read(out/'residue-centred.json');by={r['id']:r for r in info['records']};tokens,meta=covered_tokens(root,set(by));table=pr.ResidueTable(ROOT/'runtime')
    with np.load(out/'residue-centred.npz') as a:targets={cid:a[f"{r['key']}/target"].copy() for cid,r in by.items()}
    train=[c for c in by if meta[c]['split']=='train'];val=[c for c in by if meta[c]['split']=='val'];pred={};weights={};arrays={}
    def features(cid,name):
        if name=='type+RSA':return np.c_[tokens[cid]['aa'],np.nan_to_num(table.row(cid)['rsa'][:,1],nan=0)].astype(float)
        return tokens[cid]['p6c-control'][0 if name=='bound' else 1].astype(float)
    for name in ['free','bound','type+RSA']:
        x=np.concatenate([features(c,name)[np.isfinite(targets[c]).all((1,2))] for c in train]);y=np.concatenate([targets[c][np.isfinite(targets[c]).all((1,2))] for c in train]).reshape(len(x),160)
        mean=x.mean(0);scale=np.maximum(x.std(0),1e-6);x=np.c_[(x-mean)/scale,np.ones(len(x))];penalty=np.eye(x.shape[1])*(.001*len(x));penalty[-1,-1]=0
        coef=np.linalg.solve(x.T@x+penalty,x.T@y);weights[name+'/coef']=coef;weights[name+'/mean']=mean;weights[name+'/scale']=scale
        pred[name]={c:(np.c_[(features(c,name)-mean)/scale,np.ones(meta[c]['n'])]@coef).reshape(meta[c]['n'],2,80) for c in val}
        for c in val:arrays[f"{by[c]['key']}/{name}"]=pred[name][c].astype(np.float32)
    flagged={r['id'] for r in read(root/'leakage.json')['records'] if r['affected']}
    metrics={scope:{name:r2_metrics(ids,targets,pr_) for name,pr_ in pred.items()} for scope,ids in [('all',val),('without_detected_overlap',[c for c in val if c not in flagged])]}
    for path,data in [('centred-ridge-weights.npz',weights),('centred-ridge-predictions.npz',arrays)]:
        with (out/path).open('xb') as f:np.savez_compressed(f,**data)
    atomic_json(out/'centred-ridge.json',serialisable(dict(metrics=metrics,train_records=len(train),train_targets=sum(np.isfinite(targets[c]).all((1,2)).sum() for c in train),alpha=.001,protocol='One target per valid surface residue; training feature mean/std; intercept unpenalised; no validation tuning; paired outputs at the same vertex')))
    print(json.dumps(metrics),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['lookup','ridge']);p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();require_compute(threads=a.workers,allow_comp1400=True)
    if a.phase=='lookup':lookup(Path(a.root),Path(a.out),a.workers)
    else:ridge(Path(a.root),Path(a.out))
