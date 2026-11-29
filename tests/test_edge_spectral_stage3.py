"""Double-centred projection: invariants, missing entries, rank and old-path identity."""
import importlib.util,json,os
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pkatrain import production_residue as pr

OUT=Path('/home/coulson/oc/lina4225/fv-units-inbox/edge-spectral/stage3')


def value(s,t,m=None,k=2,valid=None):
    s=jnp.asarray(s,jnp.float32);t=jnp.asarray(t,jnp.float32)
    if s.ndim==2:s=s[None];t=t[None]
    mask=jnp.ones_like(s,bool) if m is None else jnp.asarray(m,bool)
    if mask.ndim==2:mask=mask[None]
    return pr.topk_energy_loss(s,t,mask,jnp.ones(len(s),bool) if valid is None else jnp.asarray(valid,bool),k,'double')


def test_global_default_and_explicit_values_and_gradients_are_bit_identical():
    spec=importlib.util.spec_from_file_location('pkatrain.stage3_reference',OUT/'before/production_residue.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    rng=np.random.default_rng(17);s=jnp.asarray(rng.normal(size=(2,6,7)),jnp.float32);t=jnp.asarray(rng.normal(size=(2,6,7)),jnp.float32);mask=jnp.asarray(rng.random((2,6,7))>.2);valid=jnp.ones(2,bool)
    for k in [1,4,9]:
        ref=old.topk_energy_loss(s,t,mask,valid,k);gr=jax.grad(lambda x:old.topk_energy_loss(x,t,mask,valid,k)[0])(s)
        for kwargs in [{},{'centre':'global'}]:
            new=pr.topk_energy_loss(s,t,mask,valid,k,**kwargs);gn=jax.grad(lambda x:pr.topk_energy_loss(x,t,mask,valid,k,**kwargs)[0])(s)
            for a,b in zip(ref,new):assert np.asarray(a).tobytes()==np.asarray(b).tobytes()
            assert np.asarray(gr).tobytes()==np.asarray(gn).tobytes()


@pytest.mark.parametrize('holes',[False,True])
def test_double_invariant_to_additive_row_column_logits_and_scaling(holes):
    rng=np.random.default_rng(8);s=rng.normal(size=(7,8));t=rng.normal(size=(7,8));m=np.zeros((7,8),bool);m[:6,:7]=True
    if holes:m[1,2]=False;m[3,4]=False;m[5,0]=False
    row=rng.normal(size=(7,1))*7;col=rng.normal(size=(1,8))*7;base,c=value(s,t,m);assert c==1
    np.testing.assert_allclose(value(s+row+col,t,m)[0],base,atol=3e-5)
    np.testing.assert_allclose(value(s,t+row+col,m)[0],base,atol=3e-5)
    for scale in [.001,-2.,1000.]:np.testing.assert_allclose(value(scale*s,t,m)[0],base,atol=3e-5)


def test_masked_centring_agrees_with_independent_additive_least_squares():
    rng=np.random.default_rng(9);s=rng.normal(size=(7,8)).astype(np.float32);t=rng.normal(size=(7,8)).astype(np.float32);m=np.zeros((7,8),bool);m[:6,:7]=True;m[0,2]=False;m[3,4]=False
    ii,jj=np.nonzero(m);design=np.zeros((len(ii),15));design[np.arange(len(ii)),ii]=1;design[np.arange(len(ii)),7+jj]=1
    actual=pr.topk_double_centre(jnp.asarray(s),jnp.asarray(t),jnp.asarray(m))
    for original,result in zip([s,t],actual):
        expected=original[m]-design@np.linalg.lstsq(design,original[m],rcond=None)[0]
        np.testing.assert_allclose(np.asarray(result)[m],expected,atol=2e-5);assert not np.asarray(result)[~m].any()
        np.testing.assert_allclose(np.asarray(result).sum(0),0,atol=4e-5);np.testing.assert_allclose(np.asarray(result).sum(1),0,atol=4e-5)


def test_target_equality_rank_tail_and_low_rank_uncovered():
    rng=np.random.default_rng(1);a=rng.normal(size=(6,2));b=rng.normal(size=(7,2));a-=a.mean(0);b-=b.mean(0);t=(a@b.T).astype(np.float32)
    assert value(t,t,k=2)[1]==1;assert abs(float(value(t,t,k=2)[0]))<3e-6
    sigma=np.linalg.svd(t.astype(float)-t.mean(1,keepdims=True)-t.mean(0,keepdims=True)+t.mean(),compute_uv=False)
    np.testing.assert_allclose(value(t,t,k=1)[0],1-sigma[0]**2/np.square(sigma).sum(),atol=2e-6)
    for k in [3,99]:assert value(t,t,k=k)==(0.,0.)
    additive=np.arange(6)[:,None]+2*np.arange(7)[None,:]
    assert value(t,additive,k=1)==(0.,0.)
    assert value(np.zeros_like(t),t,k=2)==(1.,1.)


def test_padding_detached_targets_invalid_lanes_and_nonfinite_targets():
    rng=np.random.default_rng(7);s=jnp.asarray(rng.normal(size=(3,6,7)),jnp.float32);t=jnp.asarray(rng.normal(size=(3,6,7)),jnp.float32).at[2].set(5.)
    mask=jnp.ones_like(s,bool).at[:,-1,:].set(False).at[:,:,-1].set(False);valid=jnp.array([True,False,True]);fn=lambda ss,tt:pr.topk_energy_loss(ss,tt,mask,valid,2,'double')[0]
    actual,covered=pr.topk_energy_loss(s,t,mask,valid,2,'double');assert covered==.5
    gs,gt=jax.grad(fn,argnums=(0,1))(s,t);assert np.isfinite(gs).all() and np.linalg.norm(gs)>0
    assert not np.asarray(gt).any() and not np.asarray(gs)[~np.asarray(mask)].any() and not np.asarray(gs)[1:].any()
    padded=s.at[:,-1,:].set(999.);np.testing.assert_allclose(fn(padded,t),actual,atol=1e-7)
    bad=jnp.full((1,6,7),jnp.nan);badmask=jnp.ones_like(bad,bool);bv=jnp.ones(1,bool)
    loss,cov=pr.topk_energy_loss(s[:1],bad,badmask,bv,2,'double');assert loss==0 and cov==0
    grad=jax.grad(lambda x:pr.topk_energy_loss(x,bad,badmask,bv,2,'double')[0])(s[:1]);assert np.isfinite(grad).all() and not np.asarray(grad).any()


def test_double_provenance_and_invalid_centre():
    assert pr.topk_provenance(0,'crystal',5,64,'double')=={}
    assert pr.topk_provenance(.26,'crystal',5,64,'double')['edge_topk']['centre']=='double'
    assert pr.topk_provenance(.26,'crystal',4,64)['edge_topk']['centre']=='global'
    with pytest.raises(ValueError):value(np.ones((2,2)),np.eye(2),k=0)
    with pytest.raises(ValueError):pr.topk_energy_loss(jnp.ones((1,2,2)),jnp.ones((1,2,2)),jnp.ones((1,2,2),bool),jnp.ones(1,bool),1,'invalid')
