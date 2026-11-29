"""CPU-only static MaSIF consensus. No model training or surface construction."""
import time
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,diags


def candidates(a,b,k,sd,control,seed):
    """Directed SF candidates; geometry control removes descriptor selection too."""
    if control=='geometry':
        rng=np.random.default_rng(seed);v=np.stack([rng.permutation(len(b['x']))[:min(k,len(b['x']))] for _ in a['x']]);d=np.full(v.shape,sd)
    else:
        key='shuffle' if control=='shuffle' else 'desc';dall=cdist(a[key][:,0],b[key][:,1]);v=np.argsort(dall,axis=1,kind='stable')[:,:min(k,len(b['x']))];d=np.take_along_axis(dall,v,axis=1)
    u=np.repeat(np.arange(len(a['x'])),v.shape[1]);v=v.ravel();d=d.ravel()
    return u,v,d,np.exp(-np.square(d/sd))


def affinity(a,b,u,v,w,sg=2.,radius=20.):
    """Exact specified affinity, with ordinary float32 exponential underflow.

    Also return a descriptor-independent compatibility graph (distance error
    <=sg) used to propose geometrically compatible RANSAC triples efficiently.
    """
    k=len(u)//len(a['x']);pairs=cKDTree(a['x']).query_pairs(radius,output_type='ndarray');rows=[];cols=[];values=[];cr=[];cc=[]
    vgrid=v.reshape(len(a['x']),k);offset=np.arange(k)
    for start in range(0,len(pairs),1024):
        p=pairs[start:start+1024];ia=p[:,0];ib=p[:,1]
        source_distance=np.linalg.norm(a['x'][ia]-a['x'][ib],axis=1)
        ra=np.broadcast_to(ia[:,None,None]*k+offset[None,:,None],(len(p),k,k));rb=np.broadcast_to(ib[:,None,None]*k+offset[None,None,:],(len(p),k,k))
        va=vgrid[ia,:,None];vb=vgrid[ib,None,:]
        target_distance=np.linalg.norm(b['x'][va]-b['x'][vb],axis=-1);delta=source_distance[:,None,None]-target_distance
        valid=(a['vertex'][ia,None,None]!=a['vertex'][ib,None,None])&(b['vertex'][va]!=b['vertex'][vb])
        r=ra[valid];c=rb[valid];value=(np.exp(-np.square(delta/sg))*np.sqrt(w[ra]*w[rb]))[valid]
        rows.append(r);cols.append(c);values.append(value.astype(np.float32));keep=(np.abs(delta)<=sg)&valid;cr.append(ra[keep]);cc.append(rb[keep])
    n=len(u)
    if rows:
        rr=np.concatenate(rows);co=np.concatenate(cols);vv=np.concatenate(values);rr2=np.concatenate(cr);co2=np.concatenate(cc)
        m=coo_matrix((np.r_[vv,vv],(np.r_[rr,co],np.r_[co,rr])),shape=(n,n)).tocsr()+diags(w.astype(np.float32))
        compat=coo_matrix((np.ones(2*len(rr2),bool),(np.r_[rr2,co2],np.r_[co2,rr2])),shape=(n,n)).tocsr();compat.sort_indices()
    else:m=diags(w.astype(np.float32)).tocsr();compat=coo_matrix((n,n),dtype=bool).tocsr()
    return m,compat


def principal(m,iterations=128,tol=1e-5):
    z=np.full(m.shape[0],1/np.sqrt(m.shape[0]),np.float32);used=0
    for i in range(iterations):
        y=m@z;size=np.linalg.norm(y)
        if size<=1e-20:return 0.,z,0.,i+1
        y/=size;used=i+1
        if np.linalg.norm(y-z)<tol:z=y;break
        z=y
    mz=m@z;value=float(z@mz);residual=float(np.linalg.norm(mz-value*z)/max(value,1e-12))
    return value,z,residual,used


def spectral(a,b,u,v,w,m):
    value,z,residual,iterations=principal(m);selected=[];used_u=set();used_v=set()
    for i in np.argsort(-z,kind='stable'):
        if z[i]<=1e-12:continue
        x=int(a['vertex'][u[i]]);y=int(b['vertex'][v[i]])
        if x in used_u or y in used_v:continue
        selected.append(int(i));used_u.add(x);used_v.add(y)
    selected=np.asarray(selected,int);pa=np.zeros(len(a['x']));pb=np.zeros(len(b['x']))
    sub=m[selected][:,selected];support=np.asarray(sub.sum(1)).ravel();weighted=z[selected]*support
    np.maximum.at(pa,u[selected],weighted);np.maximum.at(pb,v[selected],weighted)
    return dict(eigenvalue=value,affinity_sum=float(sub.sum()),selected=len(selected),eigen_residual=residual,power_iterations=iterations),pa,pb


def triples(compat,iterations,seed):
    """Fixed, geometry-guided RANSAC iterations; no eigenvector guidance.

    Uniform first match, then uniform distance-compatible second and third
    matches, using the same independent random uniforms in every control.
    A missing triangle consumes its iteration. Shared points are excluded by
    the compatibility graph; every sampled triple has source spans <=20A and
    pair-distance errors <=2A. No adaptive stopping or validation tuning.
    """
    rng=np.random.default_rng(seed);uniforms=rng.random((iterations,3));out=[]
    for x,y,z in uniforms:
        a=min(int(x*compat.shape[0]),compat.shape[0]-1);neighbors=compat.indices[compat.indptr[a]:compat.indptr[a+1]]
        if not len(neighbors):continue
        b=neighbors[min(int(y*len(neighbors)),len(neighbors)-1)];other=compat.indices[compat.indptr[b]:compat.indptr[b+1]];both=np.intersect1d(neighbors,other,assume_unique=True)
        if len(both):out.append((a,b,both[min(int(z*len(both)),len(both)-1)]))
    return np.asarray(out,int).reshape(-1,3)


def fit(source,target):
    """Batched proper point-to-point rigid fit; normals constrain inlier tests."""
    x=source-source.mean(1,keepdims=True);y=target-target.mean(1,keepdims=True);uu,_,vh=np.linalg.svd(np.swapaxes(x,1,2)@y)
    correction=np.broadcast_to(np.eye(3),(len(x),3,3)).copy();correction[:,2,2]=np.linalg.det(np.swapaxes(vh,1,2)@np.swapaxes(uu,1,2))
    rotation=np.swapaxes(vh,1,2)@correction@np.swapaxes(uu,1,2);translation=target.mean(1)-np.einsum('bij,bj->bi',rotation,source.mean(1))
    valid=(np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)>1e-4)&(np.linalg.norm(np.cross(y[:,1]-y[:,0],y[:,2]-y[:,0]),axis=1)>1e-4)
    return rotation,translation,valid


def ransac(a,b,u,v,w,compat,seed,iterations=4096):
    samples=triples(compat,iterations,seed);best={r:dict(count=0,weighted=0.,rotation=None,translation=None) for r in [1.,1.5,2.]}
    pa={r:np.zeros(len(a['x'])) for r in best};pb={r:np.zeros(len(b['x'])) for r in best}
    if not len(samples):return best,pa,pb,0
    rr,tt,valid=fit(a['x'][u[samples]],b['x'][v[samples]]);rr=rr[valid];tt=tt[valid]
    for start in range(0,len(rr),32):
        r=rr[start:start+32];t=tt[start:start+32];moved=np.einsum('hij,pj->hpi',r,a['x'])+t[:,None,:];normal=np.einsum('hij,pj->hpi',r,a['n'])
        squared=np.sum(np.square(moved[:,u]-b['x'][v][None]),axis=-1);facing=np.sum(normal[:,u]*b['n'][v][None],axis=-1)<-.5
        for radius in best:
            inlier=(squared<=radius**2)&facing;count=inlier.sum(1);weighted=inlier@w;order=np.lexsort((weighted,count));i=int(order[-1]);old=best[radius]
            if count[i]>old['count'] or count[i]==old['count'] and weighted[i]>old['weighted']:
                old.update(count=int(count[i]),weighted=float(weighted[i]),rotation=r[i].copy(),translation=t[i].copy());pa[radius].fill(0);pb[radius].fill(0)
                np.maximum.at(pa[radius],u[inlier[i]],w[inlier[i]]);np.maximum.at(pb[radius],v[inlier[i]],w[inlier[i]])
    return best,pa,pb,len(rr)


def run_direction(a,b,k,sd,control,seed,iterations=4096):
    start=time.perf_counter();u,v,d,w=candidates(a,b,k,sd,control,seed);m,compat=affinity(a,b,u,v,w);setup=time.perf_counter()-start
    start=time.perf_counter();spec,sa,sb=spectral(a,b,u,v,w,m);spec_time=time.perf_counter()-start
    start=time.perf_counter();ran,ra,rb,fits=ransac(a,b,u,v,w,compat,seed,iterations);ran_time=time.perf_counter()-start
    native=np.sum(np.square(a['x'][u]-b['x'][v]),axis=1)<=1.5**2;native&=np.sum(a['n'][u]*b['n'][v],axis=1)<-.5
    return dict(spectral=spec,ransac=ran,candidates=len(u),fitted_hypotheses=fits,native_candidate_fraction=float(native.mean()),seconds=dict(setup=setup,spectral=spec_time,ransac=ran_time)),dict(spectral=(sa,sb),ransac={r:(ra[r],rb[r]) for r in ra})
