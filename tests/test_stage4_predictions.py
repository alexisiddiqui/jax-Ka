"""Independent projection algebra and paired-bootstrap controls for stage 4."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from stage4_predictions import prediction_metrics,bootstrap,METRICS
from stage3_spectra import centred_matrices,stats


def oracle(s,t,k=4):
    g,d=centred_matrices(s);gt,dt=centred_matrices(t);m=g-d;u,sigma,vh=np.linalg.svd(gt,full_matrices=False);keep=sigma[:k]>max(sigma[0]*1e-6,1e-8);u=u[:,:k][:,keep];v=vh[:k][keep].T;e=np.square(g).sum()
    pm=u.T@m@v;pd=u.T@d@v
    return dict(c_G4=np.square(pm+pd).sum()/e,c_G_M4=np.square(pm).sum()/e,c_G_D4=np.square(pd).sum()/e,c_G_cross4=2*np.sum(pm*pd)/e)


def test_credits_match_independent_svd_and_cross_term():
    rng=np.random.default_rng(4);s=rng.normal(size=(7,8))+rng.normal(size=(7,1))*2;t=rng.normal(size=(7,8))+rng.normal(size=(1,8))
    actual=prediction_metrics(s.astype(np.float32),t.astype(np.float32),np.ones_like(s,bool));expected=oracle(s,t)
    for k,v in expected.items():np.testing.assert_allclose(actual[k],v,atol=2e-5)
    np.testing.assert_allclose(actual['c_G4'],actual['c_G_M4']+actual['c_G_D4']+actual['c_G_cross4'],atol=2e-5)
    assert abs(actual['c_G_cross4'])>1e-4


def test_pure_marginal_and_pure_interaction_predictions():
    rng=np.random.default_rng(2);t=rng.normal(size=(7,8)).astype(np.float32);u=np.arange(7,dtype=np.float32)-3;v=np.arange(8,dtype=np.float32)-3.5
    additive=u[:,None]+v[None,:];a=prediction_metrics(additive,t,np.ones_like(t,bool))
    assert a['m_S']==1 and a['c_G_D4']==0 and a['c_D4'] is None
    np.testing.assert_allclose(a['c_G4'],a['c_G_M4'],atol=2e-5);np.testing.assert_allclose(a['c_G_cross4'],0,atol=2e-5)
    pair=u[:,None]*v[None,:];b=prediction_metrics(pair,t,np.ones_like(t,bool));assert b['m_S']==0 and b['c_G_M4']==0
    np.testing.assert_allclose(b['c_G4'],b['c_G_D4'],atol=2e-5)


def test_padding_and_double_credit_shift_invariance():
    rng=np.random.default_rng(17);s=rng.normal(size=(9,10)).astype(np.float32);t=rng.normal(size=(9,10)).astype(np.float32);m=np.zeros_like(s,bool);m[:7,:8]=True
    base=prediction_metrics(s,t,m);s[~m]=999;t[~m]=-777;pad=prediction_metrics(s,t,m)
    for k in METRICS:
        if base[k] is not None:np.testing.assert_allclose(base[k],pad[k],atol=1e-7)
    shifted=prediction_metrics(s+np.arange(9,dtype=np.float32)[:,None]+np.arange(10,dtype=np.float32)[None,:],t,m)
    for k in ['c_D4','c_D5']:np.testing.assert_allclose(base[k],shifted[k],atol=3e-5)


def test_rank_and_zero_targets_are_explicitly_uncovered():
    s=np.arange(56,dtype=np.float32).reshape(7,8);mask=np.ones_like(s,bool);a=prediction_metrics(s,np.zeros_like(s),mask)
    assert not a['global_covered'] and a['c_G4'] is None and a['c_D4'] is None and a['m_T'] is None
    t=np.arange(7,dtype=np.float32)[:,None]+2*np.arange(8,dtype=np.float32)[None,:];b=prediction_metrics(s,t,mask)
    assert b['global_covered'] and not b['D4_covered'] and b['target_rank_D']==0


def test_stage3_spectrum_refactor_preserves_old_values():
    p=Path('/home/coulson/oc/lina4225/fv-units-inbox/edge-spectral/stage4/before/stage3_spectra.py');spec=importlib.util.spec_from_file_location('stage4_before_spectra',p);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old);rng=np.random.default_rng(6)
    for t in [rng.normal(size=(8,9)),np.ones((7,8)),np.arange(7)[:,None]+np.arange(8)[None,:],np.empty((0,2))]:assert stats(t)==old.stats(t)


def test_paired_bootstrap_constant_shifts_and_mean_additivity():
    control=[];model=[]
    for cls in ['abag_fv','abag_other','hetero','homo']:
        for i in range(6):
            c=dict(id=f'{cls}-{i}',cls=cls,**{k:i*.01 for k in METRICS});x=dict(c)
            for k in METRICS:x[k]+=.2 if k!='m_T' else 0
            for k,d in [('c_G4',.2),('c_G_M4',.1),('c_G_D4',.07),('c_G_cross4',.03)]:x[k]=c[k]+d
            control.append(c);model.append(x)
    result=bootstrap(model,control,200)
    for r in result.values():
        m=r['metrics'];np.testing.assert_allclose([m['m_S']['delta_median'],*m['m_S']['ci95_median']],.2,atol=1e-12);assert m['m_T']['delta_median']==0
        np.testing.assert_allclose(m['c_G4']['delta_mean'],sum(m[k]['delta_mean'] for k in ['c_G_M4','c_G_D4','c_G_cross4']),atol=1e-12)

    filtered=bootstrap(model,control,200,fields=['c_G4'])
    for cls in result:assert filtered[cls]['metrics']=={'c_G4':result[cls]['metrics']['c_G4']}
