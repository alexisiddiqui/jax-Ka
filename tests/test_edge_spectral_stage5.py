"""Signed, scale-aware target matching and frozen global/double regressions."""
import importlib.util
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pkatrain import production_residue as pr

OUT=Path('/home/coulson/oc/lina4225/fv-units-inbox/edge-spectral/stage5')


def value(s,t,mask=None,k=2,valid=None):
    s,t=jnp.asarray(s,jnp.float32),jnp.asarray(t,jnp.float32)
    if s.ndim==2:s=s[None];t=t[None]
    m=jnp.ones_like(s,bool) if mask is None else jnp.asarray(mask,bool)
    if m.ndim==2:m=m[None]
    return pr.topk_energy_loss(s,t,m,jnp.ones(len(s),bool) if valid is None else jnp.asarray(valid,bool),k,'signed')


def oracle(s,t,m,k):
    """Independent float64 masked least-squares centring and truncated target."""
    ii,jj=np.nonzero(m);design=np.zeros((len(ii),sum(m.shape)))
    design[np.arange(len(ii)),ii]=1;design[np.arange(len(ii)),m.shape[0]+jj]=1
    def residual(x):
        d=np.zeros_like(x,dtype=float);d[m]=x[m]-design@np.linalg.lstsq(design,x[m],rcond=None)[0];return d
    d=residual(s);dt=residual(t);g=np.zeros_like(s,dtype=float);g[m]=s[m]-s[m].mean()
    u,sigma,vh=np.linalg.svd(dt,full_matrices=False);tk=(u[:,:k]*sigma[:k])@vh[:k]
    return 1-np.sum(d*tk)/(np.linalg.norm(g)*np.linalg.norm(tk)),tk


@pytest.mark.parametrize('holes',[False,True])
def test_old_global_and_double_values_gradients_and_provenance_bit_identical(holes):
    spec=importlib.util.spec_from_file_location('pkatrain.stage5_before',OUT/'before/production_residue.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    rng=np.random.default_rng(50);s=jnp.asarray(rng.normal(size=(2,6,7)),jnp.float32);t=jnp.asarray(rng.normal(size=(2,6,7)),jnp.float32)
    mask=np.zeros(s.shape,bool);mask[:,:5,:6]=True
    if holes:mask[:,1,2]=False;mask[:,3,4]=False
    mask=jnp.asarray(mask);valid=jnp.array([True,False])
    for centre in ['global','double']:
        for k in [1,3,9]:
            fn=lambda mod,x:mod.topk_energy_loss(x,t,mask,valid,k,centre)
            ref=fn(old,s);actual=fn(pr,s)
            for a,b in zip(ref,actual):assert np.asarray(a).tobytes()==np.asarray(b).tobytes()
            a=jax.grad(lambda x:fn(old,x)[0])(s);b=jax.grad(lambda x:fn(pr,x)[0])(s)
            assert np.asarray(a).tobytes()==np.asarray(b).tobytes()
            assert pr.topk_provenance(.26,'crystal',k,64,centre)==old.topk_provenance(.26,'crystal',k,64,centre)


@pytest.mark.parametrize('holes',[False,True])
def test_signed_cosine_oracle_holes_padding_and_gradients(holes):
    rng=np.random.default_rng(51);s=rng.normal(size=(7,8));t=rng.normal(size=(7,8));mask=np.zeros((7,8),bool);mask[:6,:7]=True
    if holes:mask[1,2]=False;mask[3,4]=False
    expected,_=oracle(s,t,mask,2);actual,cov=value(s,t,mask)
    assert cov==1;np.testing.assert_allclose(actual,expected,atol=3e-6)
    padded=np.where(mask,s,1e6);np.testing.assert_allclose(value(padded,np.where(mask,t,np.nan),mask)[0],actual,atol=1e-7)
    gs,gt=jax.grad(lambda x,y:value(x,y,mask)[0],argnums=(0,1))(jnp.asarray(s,jnp.float32),jnp.asarray(t,jnp.float32))
    assert np.isfinite(gs).all() and np.linalg.norm(gs)>0 and not np.asarray(gs)[~mask].any() and not np.asarray(gt).any()
    np.testing.assert_allclose(np.asarray(gs).sum(),0,atol=2e-6)


@pytest.mark.parametrize('holes',[False,True])
def test_positive_scale_and_constant_invariance(holes):
    rng=np.random.default_rng(52);s=rng.normal(size=(6,7));t=rng.normal(size=(6,7));mask=np.ones(s.shape,bool)
    if holes:mask[1,2]=False;mask[4,5]=False
    baseline=value(s,t,mask)[0]
    for scale,constant in [(.001,.05),(3.,-5.),(1000.,17.)]:
        np.testing.assert_allclose(value(scale*s+constant,t,mask)[0],baseline,atol=3e-5)


def test_marginal_penalty_negative_alignment_and_scale_collapse():
    rng=np.random.default_rng(53);t=rng.normal(size=(7,8));mask=np.ones(t.shape,bool);_,tk=oracle(t,t,mask,2)
    marginal=np.arange(7.)[:,None]+2*np.arange(8.)[None,:]
    assert abs(float(value(tk,t)[0]))<2e-6
    np.testing.assert_allclose(value(-tk,t)[0],2,atol=2e-6)
    added=[float(value(tk+a*marginal,t)[0]) for a in [0,1,3]]
    assert added[0]<added[1]<added[2]<1
    collapsed=[float(value(marginal+eps*tk,t)[0]) for eps in [1,.1,.001,0]]
    assert collapsed[0]<collapsed[1]<collapsed[2] and abs(collapsed[-1]-1)<2e-6
    assert abs(collapsed[2]-1)<.001
    for s in [np.zeros_like(t),np.ones_like(t)*3]:
        loss,cov=value(s,t);assert loss==1 and cov==1
        grad=jax.grad(lambda x:value(x,t)[0])(jnp.asarray(s,jnp.float32));assert np.isfinite(grad).all()


def test_uncovered_cases_nonfinite_targets_and_batch_averaging():
    rng=np.random.default_rng(54);s=rng.normal(size=(6,7));t=rng.normal(size=(6,7))
    additive=np.arange(6.)[:,None]+np.arange(7.)[None,:]
    for bad in [np.zeros_like(t),np.ones_like(t),additive,np.full_like(t,np.nan),np.full_like(t,np.inf)]:
        assert value(s,bad)==(0.,0.)
        grad=jax.grad(lambda x:value(x,bad)[0])(jnp.asarray(s,jnp.float32));assert np.isfinite(grad).all() and not np.asarray(grad).any()
    assert value(s,t,k=99)==(0.,0.)
    assert value(s,t,mask=np.zeros_like(s,bool))==(0.,0.)
    m=np.zeros_like(s,bool);m[0,0]=True;assert value(s,t,m,k=1)==(0.,0.)
    lowrank=np.outer(np.arange(6.)-2.5,np.arange(7.)-3);assert value(s,lowrank,k=2)==(0.,0.)
    result=value(np.stack([s,s,s]),np.stack([t,t,np.ones_like(t)]),valid=[True,False,True])
    np.testing.assert_allclose(result[0],value(s,t)[0],atol=1e-7);assert result[1]==.5


def test_signed_provenance_bound_target_and_edge_head_gradient():
    assert pr.topk_provenance(0,'crystal',5,64,'signed')=={}
    info=pr.topk_provenance(.26,'crystal',5,64,'signed')['edge_topk']
    assert info['centre']=='signed' and 'signed' in info['loss'] and 'signed' in info['skips']
    rng=np.random.default_rng(55);p=pr.initialize_edges({'head':{'w':jnp.zeros((64,1))}},17)
    free=jnp.asarray(rng.normal(size=(1,8,64)),jnp.float32);bound=jnp.asarray(rng.normal(size=(1,8,64)),jnp.float32)
    a=jnp.array([[0,1,2,3]]);b=jnp.array([[4,5,6,7]]);mask=jnp.ones((1,4,4),bool);valid=jnp.ones(1,bool)
    fn=lambda pp,zz:pr.topk_terms(pp,free,zz,a,b,mask,jnp.zeros(mask.shape),valid,'bound',1,'signed')[0]
    gp,gb=jax.grad(fn,argnums=(0,1))(p,bound)
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(gp))
    assert any(np.linalg.norm(np.asarray(x))>0 for x in jax.tree.leaves(gp)) and not np.asarray(gb).any()
