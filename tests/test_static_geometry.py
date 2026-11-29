"""Static geometric consensus: rigid placement, affinity, controls and normals."""
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/4_backbone/scripts/edge-spectral/v1'))
from static_geometry import candidates,affinity,principal,run_direction,fit


def clouds():
    rng=np.random.default_rng(17);x=rng.uniform(-5,5,(12,3));n=rng.normal(size=x.shape);n/=np.linalg.norm(n,axis=1,keepdims=True)
    r=np.array([[0.,-1,0],[1,0,0],[0,0,1]]);t=np.array([8.,2.,-4.]);desc=rng.normal(size=(12,2,8))
    a=dict(x=x,n=n,desc=desc,shuffle=desc[::-1],vertex=np.arange(12))
    b=dict(x=x@r.T+t,n=-n@r.T,desc=desc[:,::-1].copy(),shuffle=desc[::-1,::-1].copy(),vertex=np.arange(12))
    return a,b,r,t


def test_ransac_recovers_proper_rigid_pose_and_opposed_normals():
    a,b,r,t=clouds();result,_=run_direction(a,b,1,1.,'real',17,iterations=128)
    for radius in [1.,1.5,2.]:
        row=result['ransac'][radius];assert row['count']==12
        np.testing.assert_allclose(row['rotation'],r,atol=1e-10);np.testing.assert_allclose(row['translation'],t,atol=1e-10)
    b['n']=-b['n'];other,_=run_direction(a,b,1,1.,'real',17,iterations=128)
    assert other['ransac'][1.5]['count']==0


def test_affinity_matches_formula_and_conflicts_are_zero():
    a,b,_,_=clouds();u,v,d,w=candidates(a,b,2,1.,'real',17);m,_=affinity(a,b,u,v,w);m=m.toarray();expected=np.zeros_like(m)
    for i in range(len(u)):
        for j in range(len(u)):
            du=np.linalg.norm(a['x'][u[i]]-a['x'][u[j]]);dv=np.linalg.norm(b['x'][v[i]]-b['x'][v[j]])
            if i==j:expected[i,j]=w[i]
            elif u[i]!=u[j] and v[i]!=v[j] and du<=20:expected[i,j]=np.exp(-((du-dv)/2)**2)*np.sqrt(w[i]*w[j])
    np.testing.assert_allclose(m,expected,atol=1e-7)


def test_power_iteration_matches_exact_eigenvalue():
    a,b,_,_=clouds();u,v,_,w=candidates(a,b,2,1.,'real',17);m,_=affinity(a,b,u,v,w);value,z,residual,_=principal(m)
    np.testing.assert_allclose(value,np.linalg.eigvalsh(m.toarray())[-1],rtol=1e-4);assert residual<1e-4


def test_geometry_control_does_not_leak_descriptor_candidate_selection():
    a,b,_,_=clouds();first=candidates(a,b,5,1.,'geometry',17);a['desc']*=100;b['desc']+=999
    second=candidates(a,b,5,1.,'geometry',17)
    for x,y in zip(first,second):np.testing.assert_array_equal(x,y)
    np.testing.assert_allclose(first[3],np.exp(-1.))


def test_fit_never_uses_reflection():
    rng=np.random.default_rng(7);x=rng.normal(size=(1,6,3));y=x*np.array([-1.,1,1]);r,t,valid=fit(x,y)
    assert valid[0] and np.linalg.det(r[0])>.99999
    assert np.sqrt(np.mean(np.square(x@r[0].T+t[0]-y)))>.01
