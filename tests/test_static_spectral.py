"""Amended static matching: candidates, invariant normals, poses and second pass."""
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/4_backbone/scripts/edge-spectral/v1'))
from static_spectral import candidate_sets,basis,geometry_matrix,weighted_fit,postcheck,spectral_two_pass,edge_logits
from test_static_geometry import clouds


def model_clouds():
    a,b,_,_=clouds();rng=np.random.default_rng(12)
    for c in [a,b]:c['z']=rng.normal(size=(12,4)).astype(np.float32);c['z_shuffle']=c['z'][::-1];c['CA']=c['x']-3*c['n']
    head=dict(hidden=dict(w=rng.normal(size=(8,4)).astype(np.float32),b=np.zeros(4,np.float32)),out=dict(w=rng.normal(size=(4,1)).astype(np.float32),b=np.zeros(1,np.float32)))
    return a,b,head


def test_model_candidates_are_mutual_and_do_not_depend_on_masif():
    a,b,h=model_clouds();u,v,sets=candidate_sets(a,b,h,2.,'real',17);idx,w=sets['C3-k5'];pairs=set(zip(u[idx],v[idx]))
    logits=edge_logits(h,np.repeat(a['z'],12,axis=0),np.tile(b['z'],(12,1))).reshape(12,12)
    row=np.argsort(-logits,axis=1,kind='stable')[:,:5];col=np.argsort(-logits,axis=0,kind='stable')[:5]
    assert pairs=={(i,j) for i in range(12) for j in range(12) if j in row[i] and i in col[:,j]}
    a['desc']*=100;b['desc']+=100;uu,vv,new=candidate_sets(a,b,h,2.,'real',17);j,q=new['C3-k5']
    assert pairs==set(zip(uu[j],vv[j]));np.testing.assert_allclose(w,q)
    idx4,w4=sets['C4-k5'];assert np.array_equal(idx,idx4) and np.all(w4<=w)
    idx1,_=sets['C1-k5'];idx5,_=sets['C5-k5'];assert set(idx5)==set(idx)|set(idx1)


def test_normal_kernel_is_rigid_invariant_and_uses_opposition():
    a,b,_,_=clouds();u=v=np.arange(12);original=basis(a,b,u,v)
    normal=geometry_matrix(original,2.,True).toarray();plain=geometry_matrix(original,2.,False).toarray();np.testing.assert_allclose(normal,plain,atol=1e-6)
    r=np.array([[1.,0,0],[0,0,-1],[0,1,0]]);a['x']=a['x']@r.T+np.array([100.,20.,-9.]);a['n']=a['n']@r.T
    changed=geometry_matrix(basis(a,b,u,v),2.,True).toarray();np.testing.assert_allclose(changed,normal,atol=2e-6)
    b['n']=-b['n'];wrong=geometry_matrix(basis(a,b,u,v),2.,True).toarray();assert wrong.sum()<.8*normal.sum()


def test_geometry_tolerance_has_amended_half_factor_and_sparse_threshold():
    data=dict(rows=np.array([0]),cols=np.array([1]),delta2=np.array([4.]),angles=np.array([0.]),n=2)
    for sigma in [1,2,3]:np.testing.assert_allclose(geometry_matrix(data,sigma,False)[0,1],np.exp(-4/(2*sigma*sigma)))
    data['delta2'][:]=1e6;assert geometry_matrix(data,1,False).nnz==0


def test_reflection_is_flagged_and_proper_rotation_is_retained():
    a,b,_,_=clouds();y=a['x']*np.array([-1.,1.,1.]);pose=weighted_fit(a['x'],y,np.ones(12))
    assert pose['rank']==3 and pose['unconstrained_det']<0 and pose['reflection']
    assert np.linalg.det(pose['rotation'])>.999999
    a['CA']=a['x'];b['x']=y;b['CA']=y;p=postcheck(a,b,np.arange(12),np.arange(12),np.arange(12),np.ones(12));assert not p['valid'] and p['reflection']


def test_CA_clash_gate_and_planar_reflection_ambiguity():
    x=np.array([[0.,0,0],[4,0,0],[0,4,0],[4,4,0]]);a=dict(x=x,CA=x-np.array([0,0,3.]));b=dict(x=x,CA=x+np.array([0,0,3.]))
    idx=np.arange(4);p=postcheck(a,b,idx,idx,idx,np.ones(4));assert p['rank']==2 and p['valid'] and not p['clash']
    b['CA']=a['CA'];p=postcheck(a,b,idx,idx,idx,np.ones(4));assert p['clash'] and p['CA_clash_fraction']==1 and not p['valid']


def test_second_pass_removes_accepted_match_indices_and_logs_participation():
    a,b,_,_=clouds();a['CA']=a['x'];b['CA']=b['x'];u=v=np.arange(12);m=csr_matrix(np.ones((12,12),np.float32))
    rows,selected=spectral_two_pass(a,b,u,v,np.ones(12),m)
    assert len(rows)==2 and rows[0]['accepted']==12 and rows[1]['accepted']==0
    np.testing.assert_allclose(rows[0]['participation'],12,rtol=1e-5)
    assert not set(selected[0][0])&set(selected[1][0])


def test_reverse_mutual_descriptor_candidates_use_both_orientations():
    a,b,h=model_clouds();u,v,sets=candidate_sets(a,b,h,2.,'real',17)
    from scipy.spatial.distance import cdist
    df=cdist(a['desc'][:,0],b['desc'][:,1]);dr=cdist(a['desc'][:,1],b['desc'][:,0])
    for k in [1,3]:
        idx,_=sets[f'C2-k{k}'];rows=np.argsort(df,axis=1,kind='stable')[:,:k];cols=np.argsort(dr,axis=0,kind='stable')[:k]
        expected={(i,j) for i in range(12) for j in range(12) if j in rows[i] and i in cols[:,j]}
        assert set(zip(u[idx],v[idx]))==expected


def test_matched_model_shuffle_is_an_edge_reindexing():
    a,b,h=model_clouds();u,v,real=candidate_sets(a,b,h,2.,'real',17);su,sv,shuf=candidate_sets(a,b,h,2.,'shuffle',17)
    idx,w=real['C3-k5'];j,q=shuf['C3-k5'];expected={(11-int(u[i]),11-int(v[i])):float(value) for i,value in zip(idx,w)}
    assert set(expected)==set(zip(su[j],sv[j]))
    for i,value in zip(j,q):np.testing.assert_allclose(value,expected[su[i],sv[i]],rtol=1e-6)
