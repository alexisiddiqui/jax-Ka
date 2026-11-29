"""Target-only SVD matching: values, padding, gradients and whole-Fv sides."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pkatrain import production_residue as pr


def loss(s,t,mask=None,k=1,valid=None):
    s,t=jnp.asarray(s,jnp.float32),jnp.asarray(t,jnp.float32)
    if s.ndim==2:s=s[None];t=t[None]
    return pr.topk_energy_loss(s,t,jnp.ones_like(s,bool) if mask is None else jnp.asarray(mask,bool),
                               jnp.ones(s.shape[0],bool) if valid is None else jnp.asarray(valid),k)


def test_energy_value_matches_numpy_projection():
    rng=np.random.default_rng(2);s=rng.normal(size=(5,4)).astype(np.float32);t=rng.normal(size=(5,4)).astype(np.float32)
    u,_,vh=np.linalg.svd(t-t.mean(),full_matrices=False);c=s-s.mean()
    for k in [1,2,4,8]:
        kk=min(k,4);expected=1-np.square(u[:,:kk].T@c@vh[:kk].T).sum()/np.square(c).sum()
        value,covered=loss(s,t,k=k);np.testing.assert_allclose(value,expected,atol=1e-6);assert covered==1


def test_aligned_orthogonal_and_mixed_energy():
    t=np.array([[-2,2],[1,-1]],np.float32);other=np.array([[-1,1],[-2,2]],np.float32)
    assert abs(float(loss(t,t)[0]))<1e-6
    assert abs(float(loss(other,t)[0])-1)<1e-6
    assert abs(float(loss(t+other,t)[0])-.5)<1e-6


def test_bound_equal_free_centres_target_and_preserves_rank_tail():
    rng=np.random.default_rng(9);s=rng.normal(size=(5,4)).astype(np.float32)+7
    assert abs(float(loss(s,s,k=4)[0]))<1e-6
    sigma=np.linalg.svd(s-s.mean(),compute_uv=False)
    np.testing.assert_allclose(loss(s,s,k=1)[0],1-sigma[0]**2/np.square(sigma).sum(),atol=1e-6)
    p=pr.initialize_edges({'head':{'w':jnp.zeros((64,1))}},17);z=jnp.asarray(rng.normal(size=(1,6,64)),jnp.float32)
    a=jnp.array([[0,1,2]]);b=jnp.array([[3,4,5]]);m=jnp.ones((1,3,3),bool)
    value,covered=pr.topk_terms(p,z,z,a,b,m,jnp.zeros_like(m,dtype=float),jnp.ones(1,bool),'bound',4)
    assert abs(float(value))<2e-5 and covered==1


def test_drsa_residues_take_priority_then_surface_fill():
    r=dict(chain=np.repeat([0,1],6),side=np.repeat([0,1],6),rsa=np.tile([.2,.8],(12,1)).astype(np.float32),
           i=np.array([0]),j=np.array([6]),d=np.array([3.]))
    r['rsa'][[2,3,4,5,8,9,10,11]]=[.8,.8]
    r['rsa'][0]=[.01,.05]  # positive dRSA must enter even below RSA_free=0.1
    active=np.ones(12,bool);active[5]=False
    a,b,m,_=pr.topk_grid(r,active,4,np.random.default_rng(17))
    assert {0,1}<=set(a[m.any(1)]) and {6,7}<=set(b[m.any(0)])
    assert 5 not in a[m.any(1)] and len(set(a[m.any(1)]))==4
    r['rsa'][:]=[.2,.8]
    x=pr.topk_grid(r,active,3,np.random.default_rng(17));y=pr.topk_grid(r,active,3,np.random.default_rng(17))
    for xx,yy in zip(x,y):assert np.array_equal(xx,yy)
    assert x[2].all() and np.all(r['side'][x[0]]==0) and np.all(r['side'][x[1]]==1)


def test_padding_batch_mask_and_degenerate_targets():
    s=np.array([[-1,3],[2,-2]],np.float32);t=np.array([[-2,2],[1,-1]],np.float32)
    sp=np.full((2,5,4),999.,np.float32);tp=np.full_like(sp,-777.);m=np.zeros_like(sp,bool)
    sp[0,:2,:2]=s;tp[0,:2,:2]=t;m[0,:2,:2]=True
    m[1]=True;tp[1]=3  # constant target is skipped, even with a valid batch lane
    np.testing.assert_allclose(loss(sp,tp,m)[0],loss(s,t)[0],atol=1e-6)
    assert float(loss(sp,tp,m)[1])==.5
    assert loss(sp,tp,m,valid=[False,True])[0]==0
    for target in [np.zeros((3,4)),np.ones((3,4))]:
        value,covered=loss(np.ones((3,4)),target);assert value==0 and covered==0
    assert np.isfinite(float(loss(np.zeros_like(t),t)[0]))


def test_target_is_detached_and_padding_has_no_gradient():
    s=jnp.array([[[-1.,3.,9.],[2.,-2.,8.],[7.,6.,5.]]]);t=jnp.array([[[-2.,2.,4.],[1.,-1.,4.],[4.,4.,4.]]])
    mask=jnp.array([[[True,True,False],[True,True,False],[False,False,False]]]);valid=jnp.array([True])
    fn=lambda ss,tt:pr.topk_energy_loss(ss,tt,mask,valid,1)[0]
    gs,gt=jax.grad(fn,argnums=(0,1))(s,t)
    assert np.isfinite(gs).all() and np.linalg.norm(gs)>0
    assert np.array_equal(gt,np.zeros_like(gt)) and np.all(np.asarray(gs)[~np.asarray(mask)]==0)


def test_whole_fv_grid_joins_h_and_l_and_uses_within_target():
    from test_fv_training_sides import side_row
    r,_=side_row();r['rsa'][:]=[.2,.8]
    a,b,m,t=pr.topk_grid(r,np.ones(6,bool),8,np.random.default_rng(17))
    assert set(a[m.any(1)])=={0,1,2,3} and set(b[m.any(0)])=={4,5}
    assert np.all(r['side'][a[:,None][np.broadcast_to(m,(8,8)).any(1)]]==0)
    assert np.all(r['side'][b[m.any(0)]]==1)
    expected=pr.pair_targets(r,np.repeat(a,8),np.tile(b,8)).reshape(8,8)*.6
    np.testing.assert_allclose(t,np.where(m,expected,0),atol=1e-7)
    assert not t[~m].any() and not np.any(r['side'][a[:,None]]!=0)


def test_sampling_stream_and_zero_fields_are_unchanged():
    from test_fv_training_sides import side_row
    r,_=side_row();r['rsa'][:]=[.2,.8]
    table=type('Table',(),{'row':lambda self,_:r})()
    def graph():return dict(nodes=np.zeros((2,8,24),np.float32),node_mask=np.tile(np.arange(8)<6,(2,1)))
    a=pr.attach(graph(),table,'toy',8,True,{},within='drsa')
    b=pr.attach(graph(),table,'toy',8,True,{},within='drsa',topk_cap=4)
    assert set(b)-set(a)==set(pr.TOPK_FIELDS)
    for key in a:assert a[key].tobytes()==b[key].tobytes(),key
    c=pr.attach(graph(),table,'toy',8,True,{},within='drsa',topk_cap=0)
    assert set(c)==set(a)
    for key in a:assert a[key].tobytes()==c[key].tobytes(),key


def test_training_loader_attaches_whole_fv_grid():
    from test_fv_training_sides import side_row
    from pkatrain.production_loading import AuxPinderSource
    r,_=side_row();r['rsa'][:]=[.2,.8]
    source=object.__new__(AuxPinderSource)
    source.residues=type('Table',(),{'row':lambda self,_:r})();source.by_id={'toy':dict(n=6)}
    source.sample_edges=True;source._visits={};source.decoy_retype=False;source.within_sample='drsa';source.strata=None
    source.edge_topk_cap=8
    g=dict(nodes=np.zeros((2,8,24),np.float32),node_mask=np.tile(np.arange(8)<6,(2,1)))
    result=source._residue(g,'toy',8)
    assert set(pr.TOPK_FIELDS)<=set(result)
    a,b,m=(result[k][1] for k in ['topk_a','topk_b','topk_mask'])
    assert set(a[m.any(1)])=={0,1,2,3} and set(b[m.any(0)])=={4,5}


def test_weight_zero_and_active_objective_probe(tmp_path):
    root=Path(__file__).resolve().parents[1];base=os.environ.get('EDGE_SPECTRAL_BASE_SRC')
    assert base,'Set EDGE_SPECTRAL_BASE_SRC to the immutable 22cb321 source export'
    outputs=[]
    for name,src in [('base',base),('new',root/'src')]:
        p=subprocess.run([sys.executable,str(root/'tests/edge_spectral_probe.py'),str(src)],cwd=root,
                         env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True,check=True)
        (tmp_path/(name+'.log')).write_text(p.stdout+p.stderr)
        outputs.append(json.loads(p.stdout.splitlines()[-1]))
    assert outputs[0]['plain']==outputs[1]['plain']==outputs[1]['zero_fields']
    assert outputs[0]['fields']==outputs[1]['zero_fields']
    assert outputs[1]['active']['crystal']['gradient_nonzero'] and outputs[1]['active']['bound']['gradient_nonzero']
    assert outputs[1]['standalone_without_within']
