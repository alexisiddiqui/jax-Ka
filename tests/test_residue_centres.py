"""Check residue-centre selection and complex-bootstrap arithmetic."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/4_backbone/scripts/edge-spectral/v1'))
from residue_centres import residue_centroids,nearest_centres
from centred_score import matched_permutation,contact_bootstrap,double_centre
from diagnose import D
from jaxpropka.parameters import AA_TO_INDEX


def test_exact_centroid_special_cases_and_missing_atoms():
    atoms=[dict(CA=np.array([1.,0,0]),CB=np.array([9.,0,0])),dict(CB=np.array([2.,0,0])),
           dict(CB=np.array([0.,0,0]),OG=np.array([3.,0,0])),dict(CB=np.array([4.,0,0]))]
    p,causes=residue_centroids(np.zeros((4,4,3)),atoms,np.array([AA_TO_INDEX[x] for x in 'GAST']))
    np.testing.assert_array_equal(p[:3],[[1.,0,0],[2.,0,0],[3.,0,0]])
    assert np.isnan(p[3]).all() and causes[3]=='no_heavy_atoms_beyond_CB'
    d,v=nearest_centres(np.array([[0.,0,0],[2.,0,0],[3.,0,0]]),p[:3]);assert v.tolist()==[0,1,2]
    np.testing.assert_array_equal(d,[1,0,0])


def test_matched_control_preserves_type_exposure_and_has_no_eligible_fixed_points():
    aa=np.array([0,0,0,1,1,1]);rsa=np.array([.2,.2,.3,.6,.6,.9])
    p=matched_permutation(aa,rsa,17);assert np.array_equal(aa[p],aa)
    assert np.array_equal(np.digitize(rsa[p],[.25,.5,.75]),np.digitize(rsa,[.25,.5,.75]))
    assert p.tolist()==[1,0,2,4,3,5]
    assert np.array_equal(p,matched_permutation(aa,rsa,17))


def test_complex_bootstrap_matches_literal_record_replication_with_ties():
    y=[np.array([1,0,1,0],bool),np.array([0,1,0],bool),np.array([1,0,0],bool)]
    s=[np.array([.8,.4,.4,.1]),np.array([.3,.3,.2]),np.array([.5,.6,.2])]
    w=np.array([[1,1,1],[2,0,1],[0,1,2]])
    got=contact_bootstrap(y,s,w)
    for i,counts in enumerate(w):
        labels=np.concatenate([np.tile(a,n) for a,n in zip(y,counts)]);scores=np.concatenate([np.tile(a,n) for a,n in zip(s,counts)])
        ref=D['binary_metrics'](labels,scores)
        np.testing.assert_allclose(got['contact_auroc'][i],ref['auroc'],atol=1e-12)
        np.testing.assert_allclose(got['contact_ap'][i],ref['average_precision'],atol=1e-12)


def test_double_centred_whole_surface_mean_cannot_rank_partners():
    x=np.random.default_rng(17).normal(size=(8,9));c=double_centre(x)
    np.testing.assert_allclose(c.mean(0),0,atol=1e-15);np.testing.assert_allclose(c.mean(1),0,atol=1e-15)
