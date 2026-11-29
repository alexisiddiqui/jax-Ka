import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
from masif_partner_units import antibody_family,antibody_side,inventory_fv,antibody_reference,single_heavy_domain
from masif_fv_geometry import kabsch,fv_geometry,antigen_frame,write_structure,read_chains,equivalent


def residue(key,xyz,letter='A'):
    return dict(key=list(key),name='ALA',letter=letter,atoms=[('CA','C',list(xyz))])


def domains(kind,start=0,end=0):return [dict(chain_type=kind,start=start,end=end,cdr3=[[105,'','A']])]


def test_kabsch_maps_source_into_target_without_reflection():
    rng=np.random.default_rng(9);p=rng.normal(size=(20,3));r=np.array([[0.,-1,0],[1,0,0],[0,0,1]]);t=np.array([20.,-4,3])
    fitted,translation,rmsd=kabsch(p,p@r.T+t)
    np.testing.assert_allclose(fitted,r,atol=1e-12);np.testing.assert_allclose(translation,t,atol=1e-12)
    assert rmsd<1e-12 and np.linalg.det(fitted)>0


@pytest.mark.parametrize('distance,valid',[(3.,True),(8.,True),(2.99,False),(8.01,False)])
def test_variable_domain_distance_gates(distance,valid):
    own=[residue(('H',1,''),(0,0,0))];other=[residue(('L',1,''),(distance,0,0))]
    if valid:assert fv_geometry(own,other,'A',domains('H'),'A',domains('K'),'H',2.)['VH_VL_min_CA_A']==distance
    else:
        with pytest.raises(ValueError,match='3-8'):fv_geometry(own,other,'A',domains('H'),'A',domains('K'),'H',0.)


def test_constant_domain_contact_cannot_rescue_invalid_fv_geometry():
    own=[residue(('H',1,''),(0,0,0)),residue(('H',2,''),(100,0,0))]
    other=[residue(('L',1,''),(20,0,0)),residue(('L',2,''),(104,0,0))]
    with pytest.raises(ValueError,match='3-8'):fv_geometry(own,other,'AA',domains('H'),'AA',domains('K'),'H',0.)
    with pytest.raises(ValueError,match='RMSD'):fv_geometry(own,other,'AA',domains('H'),'AA',domains('K'),'H',2.01)


def test_pinder_complement_requires_identical_antigen_frame():
    a=[residue(('G',1,''),(0,0,0))];b=[residue(('G',1,''),(.003,0,0))]
    assert antigen_frame(a,a)['rmsd_A']==0.
    with pytest.raises(ValueError,match='not identical'):antigen_frame(a,b)


def test_roles_use_numbered_domains_and_preserve_scfv():
    numbered={}
    for seq,value in [('heavy',domains('H')),('light',domains('L')),('fusion',domains('H')+domains('K'))]:
        numbered['s'+hashlib.sha256(seq.encode()).hexdigest()[:20]]=value
    assert antibody_side(['antigen','heavy'],numbered)[0]==1
    assert antibody_family('fusion',numbered)=='scFv'
    assert antibody_family('light',numbered)=='L'


def test_declared_sequence_recovers_role_when_cdr_coordinates_are_missing():
    reference='AAAQQQCCC';numbered={'s'+hashlib.sha256(reference.encode()).hexdigest()[:20]:domains('K',0,8)}
    seq,evidence,family=antibody_reference('AAA',[reference],numbered)
    assert seq==reference and family=='L' and evidence[0]['chain_type']=='K'


def test_full_fab_or_tandem_h_is_not_misclassified_as_single_domain():
    assert single_heavy_domain('A'*120,domains('H',0,110))
    assert not single_heavy_domain('A'*230,domains('H',0,110))
    assert not single_heavy_domain('A'*240,domains('H',0,110)+domains('H',120,230))


def test_chemical_variants_at_same_author_residue_are_not_merged():
    rows=[residue(('H',i,''),(i*2.,0,0)) for i in range(20)]
    components=dict(H=rows,L=[residue(('L',1,''),(0,4,0))],Ag=[residue(('G',1,''),(0,0,5))])
    changed=[dict(r) for r in rows];changed[5]=dict(changed[5],name='GLY',letter='G')
    assert not equivalent(components,dict(components,H=changed))


def test_three_chain_roundtrip_has_two_logical_sides_and_merges_aliases(tmp_path):
    entry=tmp_path/'entries/unit';entry.mkdir(parents=True)
    components=dict(H=[residue(('oldH',10,''),(0,0,0))],L=[residue(('oldL',11,''),(4,0,0))],Ag=[residue(('oldG',12,''),(0,5,0))])
    mapping=write_structure(components,entry/'AB.cif.gz');chains=read_chains(str(entry/'AB.cif.gz'))
    assert list(chains)==['H','L','G'] and mapping['side_by_residue']==[0,0,1]
    assert equivalent(components,components)
    assert len(mapping['maps']['A'])==2 and len(mapping['maps']['B'])==1
    aliases=['H-Ag-record','L-Ag-record']
    data=dict(format='pinder-pkai-fv-structures-v1',cif_sha256=hashlib.sha256((entry/'AB.cif.gz').read_bytes()).hexdigest(),
        source_record_ids=aliases,splits=['train'],split_conflict=False,**mapping)
    (entry/'structure.json').write_text(json.dumps(data))
    (tmp_path/'manifest.json').write_text(json.dumps(dict(format=data['format'],stage=1,entries=[dict(id='unit',splits=['train'],structure_sha256=hashlib.sha256((entry/'structure.json').read_bytes()).hexdigest())])))
    units,_=inventory_fv(tmp_path)
    assert units[0]['source_chain_labels']==['H','L'] and units[0]['canonical_residue_ids']==[0,1]
    assert units[1]['canonical_residue_ids']==[2] and units[0]['source_record_ids']==aliases
    assert all(u['labels_pending'] for u in units)
