"""Stage-1b vertex controls and regeneration fidelity; existing inputs only."""
import argparse,json,os,zlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pkabench.runtime import atomic_json,require_compute
from pkatrain.masif_store import MaSIFStore
from diagnose import D,read,serialisable


def orientations(root):
    for task in range(32):
        p=root/'orientations'/f'part-{task:03d}'
        with np.load(p.with_suffix('.npz')) as data:
            for row in read(p.with_suffix('.json'))['records']:
                k=row['key'];yield row,{name:data[f'{k}/{name}'].copy() for name in ['straight','flipped','owner']}


def auc(y,s):return D['binary_metrics'](y,s)['auroc']


def pairs(a,b,radius,seed):
    coo=cKDTree(a).sparse_distance_matrix(cKDTree(b),radius,output_type='coo_matrix');i,j=coo.row,coo.col;n=len(i)
    rng=np.random.default_rng(seed);ni=[];nj=[];left=n
    while left:
        x=rng.integers(len(a),size=left);y=rng.integers(len(b),size=left);keep=np.linalg.norm(a[x]-b[y],axis=1)>radius
        ni.extend(x[keep]);nj.extend(y[keep]);left=n-len(ni)
    return np.r_[i,ni].astype(int),np.r_[j,nj].astype(int),np.r_[np.ones(n,bool),np.zeros(n,bool)]


def vertex_scores(a,b,i,j):
    out={k:[] for k in ['straight_flipped','flipped_straight','symmetrised','straight_straight','flipped_flipped']}
    for start in range(0,len(i),8192):
        x=i[start:start+8192];y=j[start:start+8192]
        sf=-np.linalg.norm(a['straight'][x]-b['flipped'][y],axis=1);fs=-np.linalg.norm(a['flipped'][x]-b['straight'][y],axis=1)
        values=[sf,fs,(sf+fs)/2,-np.linalg.norm(a['straight'][x]-b['straight'][y],axis=1),-np.linalg.norm(a['flipped'][x]-b['flipped'][y],axis=1)]
        for name,value in zip(out,values):out[name].append(value)
    return {k:np.concatenate(v) if v else np.zeros(0) for k,v in out.items()}


def prepare(root,out):
    root,out=Path(root),Path(out);require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    store=MaSIFStore(read(root/'coverage-inventory.json')['source']);units={};rows=[];sums={}
    for row,regen in orientations(root):
        rec=store.store.raw(row['id']);arrays=rec['arrays'];cached=arrays['descriptors'].astype(float);diff=regen['straight'].astype(float)-cached;n=len(cached)
        stats=dict(n=n,sum=cached.sum(0),sumsq=np.square(cached).sum(0),sse=np.square(diff).sum(0))
        sd=np.sqrt(np.maximum(stats['sumsq']/n-(stats['sum']/n)**2,0));rmse=np.sqrt(stats['sse']/n)
        rows.append(dict(id=row['id'],cid=row['cid'],split=row['split'],vertices=n,RMSE_per_dim=rmse.tolist(),SD_per_dim=sd.tolist(),RMSE_over_SD_per_dim=(rmse/np.maximum(sd,1e-12)).tolist()))
        for split in [row['split'],'all']:
            if split not in sums:sums[split]=dict(n=0,sum=np.zeros(80),sumsq=np.zeros(80),sse=np.zeros(80))
            for name,value in stats.items():sums[split][name]+=value
        if row['split']=='val':
            assert np.array_equal(regen['owner'],arrays['canonical_residue_ids'][arrays['owner']])
            units[row['id']]={**regen,'vertices':arrays['vertices'].copy(),'cid':row['cid']}
    fidelity={}
    for split,stats in sums.items():
        n=stats['n'];sd=np.sqrt(np.maximum(stats['sumsq']/n-(stats['sum']/n)**2,0));rmse=np.sqrt(stats['sse']/n)
        fidelity[split]=dict(vertices=n,RMSE_per_dim=rmse.tolist(),SD_per_dim=sd.tolist(),RMSE_over_SD_per_dim=(rmse/np.maximum(sd,1e-12)).tolist(),RMSE=float(np.sqrt(stats['sse'].sum()/(80*n))),median_relative_RMSE=float(np.median(rmse/np.maximum(sd,1e-12))))
    atomic_json(out/'fidelity.json',serialisable(dict(overall=fidelity,units=rows)))
    arrays={};packed=[];by=defaultdict(list)
    for k,(uid,unit) in enumerate(sorted(units.items())):
        spec=next(s for s in store.parents['pinder',unit['cid']]['required_units'] if s['id']==uid)
        for name in ['straight','flipped','owner','vertices']:arrays[f'{k}/{name}']=unit[name]
        packed.append(dict(id=uid,key=k,cid=unit['cid'],role=spec['role']));by[unit['cid']].append(uid)
    with (out/'val-vertices.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    atomic_json(out/'val-vertices.json',dict(records=packed))
    store.close()


def vertex_sanity(out):
    out=Path(out);units={};by=defaultdict(list)
    with np.load(out/'val-vertices.npz') as data:
        for row in read(out/'val-vertices.json')['records']:
            k=row['key'];units[row['id']]={name:data[f'{k}/{name}'].copy() for name in ['straight','flipped','owner','vertices']}
            by[row['cid']].append(row['id'])
    results=[];pooled=defaultdict(lambda:defaultdict(list))
    for cid,uids in sorted(by.items()):
        assert len(uids)==2,(cid,uids)
        uids.sort();a,b=[units[x] for x in uids]
        for radius in [1.,1.5]:
            i,j,y=pairs(a['vertices'],b['vertices'],radius,[17,zlib.crc32(cid.encode()),int(radius*10)]);scores=vertex_scores(a,b,i,j)
            results.append(dict(id=cid,radius=radius,positives=int(y.sum()),auc={k:auc(y,v) if y.size else None for k,v in scores.items()}))
            pooled[radius]['y'].append(y)
            for name,value in scores.items():pooled[radius][name].append(value)
        print(json.dumps(dict(done=cid)),flush=True)
    summary={}
    for radius,values in pooled.items():
        y=np.concatenate(values.pop('y'));summary[str(radius)]=dict(positives=int(y.sum()),pooled_auc={name:auc(y,np.concatenate(v)) for name,v in values.items()},macro_auc={name:float(np.mean([r['auc'][name] for r in results if r['radius']==radius and r['auc'][name] is not None])) for name in values})
    atomic_json(out/'vertex.json',serialisable(dict(records=results,summary=summary,negative_sampling='Same number of uniformly random cross-side vertices, rejecting distance <= radius; per-record seed [17,CRC32(id),10*radius]')))
    print(json.dumps(summary),flush=True)


def main(root,out):
    out=Path(out);require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    if not (out/'val-vertices.json').exists():prepare(root,out)
    vertex_sanity(out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.root,a.out)
