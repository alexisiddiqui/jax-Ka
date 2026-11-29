import copy
import gzip
import json

import biotite.structure as struc
from biotite.structure.io import pdbx
import numpy as np
import pytest

from pkabench.pinder_native_units import (FV_SCOPE, INVENTORY_FORMAT, native_atom_sha256,
    prepared_reference, load_prepared, surface_inventory)
from pkabench.runtime import digest
from jaxpropka.topology import load_topology
from masif_annotation_pilot import export_native
from masif_surface_quality import SURFACE_POLICY
from sabdab_v7_native_scope import atom_signature


def fixture(tmp_path):
    atoms = struc.AtomArray(20)
    chains=[];numbers=[];names=[];xyz=[]
    for chain, number, offset in [('H',1,0.),('H',5,12.),('L',1,30.),('G',1,50.),('G',2,54.1)]:
        for i,name in enumerate(['N','CA','C','O']):
            chains.append(chain);numbers.append(number);names.append(name)
            xyz.append([offset+[0.,1.4,2.8,3.3][i],[0.,.3,1.,1.8][i],0.])
    atoms.chain_id[:]=chains;atoms.res_id[:]=numbers;atoms.res_name[:]='ALA'
    atoms.atom_name[:]=names;atoms.element[:]=[n[0] for n in names];atoms.coord[:]=xyz
    file=pdbx.CIFFile();pdbx.set_structure(file,atoms)
    path=tmp_path/'AB.cif.gz'
    with gzip.open(path,'wt') as stream:file.write(stream)
    top=load_topology(atoms,gap_policy='cap',freeze_disulfides=True)
    evidence=tmp_path/'structure.json'
    evidence.write_text(json.dumps(dict(cif_sha256=digest(path),side_by_residue=[0,0,0,1,1],
        antibody_scope='observed Fv; absent constant domain intentionally cropped')))
    native=dict(status='checked',source='pinder',unit_id='pinder:example',source_native_id='example',
        input_scope_id=FV_SCOPE,n_res=5,prepared_student_context_sha256=native_atom_sha256(top.atoms),
        side_by_chain=[dict(chain=c,side='B' if c=='G' else 'A') for c in ['H','L','G']],
        input_pins=[dict(path=str(p),sha256=digest(p)) for p in [path,evidence]])
    member=dict(unit_id='pinder:example',native_source_split='train',operational_role='validation',group='published:1')
    ref=prepared_reference(native,member)
    units=[dict(id='pinder/example/'+state,dataset='pinder',cid='example',state=state,
        role=role,n=len(ids),canonical_residue_ids=ids,prepared_native=ref,split='val',group='published:1',
        input_scope_id=FV_SCOPE) for state,role,ids in [('A','Ab',[0,1,2]),('B','Ag',[3,4])]]
    return ref,units,top


def test_fv_export_keeps_joint_HL_gaps_and_current_validation_membership(tmp_path):
    ref,units,top=fixture(tmp_path)
    actual,_=load_prepared(ref)
    assert native_atom_sha256(actual.atoms)==atom_signature(actual.atoms)
    assert [(k.chain,k.number) for k in actual.keys]==[('H',1),('H',5),('L',1),('G',1),('G',2)]
    # A deliberately absent legacy runtime proves export uses the pinned Fv CIF.
    for item in units:
        output=tmp_path/(item['state']+'.pdb')
        info=export_native(tmp_path/'no-legacy-source',item,output,surface_policy=SURFACE_POLICY)
        assert info['canonical_residue_ids']==item['canonical_residue_ids']
        assert info['actual_residues']==item['n']
        assert item['split']=='val' and ref['native_source_split']=='train'
    assert ref['side_by_chain']=={'H':'A','L':'A','G':'B'}


@pytest.mark.parametrize('field',['cif_sha256','native_coordinate_sha256','side_by_chain'])
def test_fv_context_changes_fail_before_export(tmp_path,field):
    ref,_,_=fixture(tmp_path);bad=copy.deepcopy(ref)
    bad[field]={'H':'B','L':'A','G':'B'} if field=='side_by_chain' else 'changed'
    with pytest.raises(ValueError):load_prepared(bad)


def test_fv_crop_evidence_rejects_a_swapped_partner_map(tmp_path):
    ref,_,_=fixture(tmp_path);path=tmp_path/'structure.json'
    data=json.loads(path.read_text());data['side_by_residue']=[1,1,1,0,0]
    path.write_text(json.dumps(data));ref['structure_sha256']=digest(path)
    with pytest.raises(ValueError,match='crop evidence'):load_prepared(ref)


def test_explicit_fv_scope_never_falls_back_to_full_partner_input(tmp_path):
    _,units,_=fixture(tmp_path);item=dict(units[0]);del item['prepared_native']
    with pytest.raises(ValueError,match='explicit pinned native reference'):
        export_native(tmp_path,item,tmp_path/'bad.pdb')


def test_fv_surface_rejects_a_partial_H_chain_only_selection(tmp_path):
    _,units,_=fixture(tmp_path);item=dict(units[0],n=2,canonical_residue_ids=[0,1])
    with pytest.raises(ValueError,match='canonical partner selection'):
        export_native(tmp_path,item,tmp_path/'bad.pdb')


@pytest.mark.parametrize('defect',['partner_missing','overlap','wrong_split'])
def test_fv_inventory_enforces_complete_disjoint_operational_pairs(tmp_path,defect):
    _,units,_=fixture(tmp_path);path=tmp_path/'inventory.json'
    data=dict(format=INVENTORY_FORMAT,surface_units=units,source_pins={})
    path.write_text(json.dumps(data));assert len(surface_inventory(path)[0])==2
    if defect=='partner_missing':data['surface_units']=units[:1]
    elif defect=='overlap':data['surface_units'][1]['canonical_residue_ids']=[2,3]
    else:data['surface_units'][0]['split']='train'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):surface_inventory(path)
