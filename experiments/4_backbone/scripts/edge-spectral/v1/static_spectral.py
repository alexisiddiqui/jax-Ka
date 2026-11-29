"""Amended static matching: C1--C5, invariant normal kernels, two pose-checked passes."""
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix,diags
from scipy.special import expit
from static_geometry import principal,ransac

ANGLE_SIGMA=np.pi/6
SPARSE_CUTOFF=1e-4


def edge_logits(head,za,zb):
    result=[]
    for start in range(0,len(za),32768):
        a=za[start:start+32768];b=zb[start:start+32768];features=np.c_[a*b,np.abs(a-b)];x=features@head['hidden']['w']+head['hidden']['b']
        h=np.float32(.5)*x*(np.float32(1)+np.tanh(np.float32(np.sqrt(2/np.pi))*(x+np.float32(.044715)*x**3)))
        result.append((h@head['out']['w']+head['out']['b'])[:,0])
    return np.concatenate(result) if result else np.zeros(0,np.float32)


def top_mask(score,k,largest=False,axis=1):
    m=np.zeros(score.shape,bool);rank=np.argsort(-score if largest else score,axis=axis,kind='stable')
    if axis==1:np.put_along_axis(m,rank[:,:min(k,score.shape[1])],True,axis=1)
    else:np.put_along_axis(m,rank[:min(k,score.shape[0]),:],True,axis=0)
    return m


def candidate_sets(a,b,head,desc_sigma,control,seed,model_variants=True):
    if control=='geometry':
        rng=np.random.default_rng(seed);df=rng.random((len(a['x']),len(b['x'])));dr=df.copy();logits=rng.random(df.shape)
        similarity=np.full(df.shape,np.exp(-1.));prob=np.full(df.shape,.5)
    else:
        key='shuffle' if control=='shuffle' else 'desc';df=cdist(a[key][:,0],b[key][:,1]);dr=cdist(a[key][:,1],b[key][:,0])
        similarity=np.exp(-np.square(df/desc_sigma))
        if model_variants:
            za=a['z_shuffle' if control=='shuffle' else 'z'];zb=b['z_shuffle' if control=='shuffle' else 'z']
            logits=edge_logits(head,np.repeat(za,len(zb),axis=0),np.tile(zb,(len(za),1))).reshape(len(za),len(zb));prob=expit(logits)
    sets={}
    for k in [5,10]:sets[f'C1-k{k}']=(top_mask(df,k),similarity)
    for k in [1,3]:sets[f'C2-k{k}']=(top_mask(df,k)&top_mask(dr,k,axis=0),similarity)
    if model_variants:
        for k in [5,10]:
            mutual=top_mask(logits,k,True)&top_mask(logits,k,True,axis=0)
            sets[f'C3-k{k}']=(mutual,prob);sets[f'C4-k{k}']=(mutual,prob*similarity)
            sets[f'C5-k{k}']=(mutual|sets[f'C1-k{k}'][0],prob*similarity)
    universe=np.logical_or.reduce([s[0] for s in sets.values()]);u,v=np.nonzero(universe)
    configurations={name:(np.flatnonzero(mask[u,v]),weights[u[mask[u,v]],v[mask[u,v]]].astype(float)) for name,(mask,weights) in sets.items()}
    return u,v,configurations


def basis(a,b,u,v):
    if len(u)<2:return dict(rows=np.zeros(0,int),cols=np.zeros(0,int),delta2=np.zeros(0),angles=np.zeros(0),n=len(u))
    pairs=cKDTree(a['x'][u]).query_pairs(20.,output_type='ndarray');i,j=pairs[:,0],pairs[:,1]
    good=(a['vertex'][u[i]]!=a['vertex'][u[j]])&(b['vertex'][v[i]]!=b['vertex'][v[j]])
    i=i[good];j=j[good];r=[];c=[];delta=[];angles=[]
    for start in range(0,len(i),262144):
        ii=i[start:start+262144];jj=j[start:start+262144];ra=a['x'][u[jj]]-a['x'][u[ii]];rb=b['x'][v[jj]]-b['x'][v[ii]]
        da=np.linalg.norm(ra,axis=1);db=np.linalg.norm(rb,axis=1);valid=(da>1e-6)&(db>1e-6)
        ii=ii[valid];jj=jj[valid];ra=ra[valid]/da[valid,None];rb=rb[valid]/db[valid,None]
        difference=np.square(da[valid]-db[valid]);possible=np.exp(-difference/18)>=SPARSE_CUTOFF
        ii=ii[possible];jj=jj[possible];ra=ra[possible];rb=rb[possible];difference=difference[possible]
        def angle(n,x):return np.arccos(np.clip(np.sum(n*x,axis=1),-1.,1.))
        d0=angle(a['n'][u[ii]],ra)-angle(-b['n'][v[ii]],rb)
        d1=angle(a['n'][u[jj]],-ra)-angle(-b['n'][v[jj]],-rb)
        r.append(ii.astype(np.int32));c.append(jj.astype(np.int32));delta.append(difference.astype(np.float32));angles.append(((d0*d0+d1*d1)/(2*ANGLE_SIGMA**2)).astype(np.float32))
    if not r:return dict(rows=np.zeros(0,int),cols=np.zeros(0,int),delta2=np.zeros(0),angles=np.zeros(0),n=len(u))
    return dict(rows=np.concatenate(r),cols=np.concatenate(c),delta2=np.concatenate(delta),angles=np.concatenate(angles),n=len(u))


def geometry_matrix(data,sigma,normals):
    values=np.exp(-data['delta2']/(2*sigma*sigma)-(data['angles'] if normals else 0));keep=values>=SPARSE_CUTOFF
    r=data['rows'][keep];c=data['cols'][keep];values=values[keep]
    return coo_matrix((np.r_[values,values],(np.r_[r,c],np.r_[c,r])),shape=(data['n'],data['n'])).tocsr()


def weighted_matrix(g,active,w):
    if not len(active):return g[:0,:0]
    matrix=g[active][:,active].copy();sqrt=np.sqrt(w)
    matrix.data*=sqrt[matrix.indices]*np.repeat(sqrt,np.diff(matrix.indptr));matrix.data[matrix.data<SPARSE_CUTOFF]=0;matrix.eliminate_zeros()
    return matrix+diags(np.where(w>=SPARSE_CUTOFF,w,0).astype(np.float32))


def weighted_fit(x,y,w):
    if len(x)<3 or np.sum(w)<=0:return None
    w=np.asarray(w,float)/np.sum(w);mx=np.sum(x*w[:,None],axis=0);my=np.sum(y*w[:,None],axis=0)
    u,s,vh=np.linalg.svd(((x-mx)*w[:,None]).T@(y-my));raw=vh.T@u.T;rank=int(np.sum(s>max(s[0]*1e-6,1e-8)))
    correction=np.eye(3);correction[2,2]=np.linalg.det(raw);r=vh.T@correction@u.T;t=my-r@mx
    return dict(rotation=r,translation=t,unconstrained_det=float(np.linalg.det(raw)),rank=rank,reflection=bool(rank==3 and np.linalg.det(raw)<0),
        fit_RMSD=float(np.sqrt(np.sum(w*np.sum(np.square(x@r.T+t-y),axis=1)))))


def postcheck(a,b,u,v,selected,weights):
    pose=weighted_fit(a['x'][u[selected]],b['x'][v[selected]],weights)
    if pose is None:return dict(valid=False,clash=False,CA_clash_fraction=None,reflection=False,rotation=None,translation=None,accepted=len(selected))
    moved=a['CA']@pose['rotation'].T+pose['translation'];dist=cKDTree(b['CA']).query(moved)[0];clash=bool(np.any(dist<2.5));fraction=float(np.mean(dist<2.5))
    pose.update(clash=clash,CA_clash_fraction=fraction,min_CA_distance=float(dist.min()),valid=not clash and not pose['reflection'] and pose['rank']>=2,accepted=len(selected))
    return pose


def spectral_pass(a,b,u,v,w,matrix,remaining):
    if not len(remaining):return dict(eigenvalue=0.,affinity_sum=0.,validated=0.,participation=0.,participation_fraction=0.,eigen_residual=0.,accepted=0,pose=postcheck(a,b,u,v,np.zeros(0,int),np.zeros(0))),np.zeros(0,int),np.zeros(0)
    sub=matrix[remaining][:,remaining];value,z,residual,iterations=principal(sub)
    if value<=1e-20:
        return dict(eigenvalue=0.,affinity_sum=0.,validated=0.,participation=0.,participation_fraction=0.,eigen_residual=0.,accepted=0,pose=postcheck(a,b,u,v,np.zeros(0,int),np.zeros(0))),np.zeros(0,int),np.zeros(0)
    order=np.argsort(-z,kind='stable');selected=[];usedu=set();usedv=set()
    for pos in order:
        if z[pos]<=1e-12:continue
        i=remaining[pos];p=int(a['vertex'][u[i]]);q=int(b['vertex'][v[i]])
        if p in usedu or q in usedv:continue
        selected.append(int(pos));usedu.add(p);usedv.add(q)
    selected=np.asarray(selected,int);global_selected=remaining[selected];selected_matrix=sub[selected][:,selected];support=np.asarray(selected_matrix.sum(1)).ravel();node=z[selected]*support
    pose=postcheck(a,b,u,v,global_selected,np.square(z[selected]));score=float(selected_matrix.sum());participation=float(1/max(np.sum(z**4),1e-20))
    row=dict(eigenvalue=float(value),affinity_sum=score,validated=score*pose['valid'],participation=participation,participation_fraction=participation/len(remaining),eigen_residual=residual,power_iterations=iterations,accepted=len(selected),pose=pose)
    return row,global_selected,node


def spectral_two_pass(a,b,u,v,w,matrix):
    remaining=np.arange(len(u));result=[];points=[]
    for pass_id in [1,2]:
        row,selected,node=spectral_pass(a,b,u,v,w,matrix,remaining);row['pass']=pass_id;result.append(row);points.append((selected,node))
        remaining=remaining[~np.isin(remaining,selected)]
    return result,points


def inliers(a,b,u,v,r,t,radius):
    if r is None:return np.zeros(len(u),bool)
    x=a['x'][u]@r.T+t;n=a['n'][u]@r.T
    return (np.sum(np.square(x-b['x'][v]),axis=1)<=radius**2)&(np.sum(n*b['n'][v],axis=1)<-.5)


def ransac_two_pass(a,b,u,v,w,compat,seed,iterations=4096):
    remaining=np.arange(len(u));rows=[];points=[]
    for pass_id in [1,2]:
        if not len(remaining):break
        best,_,_,fits=ransac(a,b,u[remaining],v[remaining],w[remaining],compat[remaining][:,remaining],seed+[pass_id],iterations);per={};pts={}
        for radius,hit in best.items():
            accepted=np.flatnonzero(inliers(a,b,u[remaining],v[remaining],hit['rotation'],hit['translation'],radius));selected=remaining[accepted]
            pose=postcheck(a,b,u,v,selected,w[selected]);row=dict(pass_id=pass_id,radius=radius,count=hit['count'],weighted=hit['weighted'],validated_count=hit['count']*pose['valid'],validated_weighted=hit['weighted']*pose['valid'],pose=pose,fitted_hypotheses=fits)
            per[str(radius)]=row;pts[str(radius)]=(selected,w[selected])
        rows.append(per);points.append(pts);primary=points[-1]['1.5'][0];remaining=remaining[~np.isin(remaining,primary)]
    return rows,points


def direction(a,b,head,desc_sigma,control,seed,model_variants=True,iterations=4096):
    start=time.perf_counter();u,v,configs=candidate_sets(a,b,head,desc_sigma,control,seed,model_variants);data=basis(a,b,u,v)
    compat_keep=data['delta2']<=4;r=data['rows'][compat_keep];c=data['cols'][compat_keep];compat=coo_matrix((np.ones(2*len(r),bool),(np.r_[r,c],np.r_[c,r])),shape=(len(u),len(u))).tocsr();compat.sort_indices()
    result={name:dict(candidates=len(active),spectral={},ransac=None) for name,(active,w) in configs.items()};point={name:dict(spectral={},ransac=None) for name in configs}
    setup=time.perf_counter()-start;start=time.perf_counter()
    for normal in [False,True]:
        for sigma in [1.,2.,3.]:
            g=geometry_matrix(data,sigma,normal)
            for name,(active,w) in configs.items():
                matrix=weighted_matrix(g,active,w);rows,points=spectral_two_pass(a,b,u[active],v[active],w,matrix);label=f'n{int(normal)}-s{int(sigma)}'
                result[name]['spectral'][label]=rows;point[name]['spectral'][label]=[(u[active][sel],v[active][sel],node) for sel,node in points]
    spec_time=time.perf_counter()-start;start=time.perf_counter()
    for name,(active,w) in configs.items():
        rows,points=ransac_two_pass(a,b,u[active],v[active],w,compat[active][:,active],seed,iterations)
        result[name]['ransac']=rows;point[name]['ransac']=[{radius:(u[active][sel],v[active][sel],node) for radius,(sel,node) in p.items()} for p in points]
    return result,point,dict(setup=setup,spectral=spec_time,ransac=time.perf_counter()-start,total=time.perf_counter()-start+setup+spec_time)
