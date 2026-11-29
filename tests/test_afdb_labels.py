import copy
import hashlib

import numpy as np
import pytest

from pkabench.afdb_labels import reconstruct,receipt_hash,assembly_chains
from pkabench.pkai_native import requested_states


def fixture(monkeypatch):
    residues=[{a:np.array([i*4,j,0],np.float32) for j,a in enumerate(['N','CA','C','O','CB','OE1'])} for i in range(3)]
    monkeypatch.setattr('pkabench.afdb_labels.parse_model',lambda raw:('DQK',residues,np.ones(3)*90))
    row=dict(unit_id='pinder:example',source='pinder',native_context_sha256='native',
        chains=[dict(chain='B',residues=3,sequence='DEK')])
    native=dict(residues=copy.deepcopy(residues),keys=[['B',i,''] for i in range(3)])
    report=dict(chain='B',accepted=True,native_sequence_sha256=hashlib.sha256(b'DEK').hexdigest(),
        donor_sequence_sha256=hashlib.sha256(b'DQK').hexdigest(),mapping_pairs=[[i,i] for i in range(3)],
        transform=dict(center=[0,0,0],rotation=np.eye(3).tolist(),reference=[5,0,0]))
    donor=dict(metadata=dict(model_sha256=hashlib.sha256(b'cif').hexdigest(),donor_id='donor'),
        arrays=dict(cif=np.frombuffer(b'cif',np.uint8)))
    bb=np.array([[r[a]+[5,0,0] for a in ['N','CA','C','O']] for r in residues],np.float32)
    shifted=bb.copy();shifted+=[1000,0,0]
    frame=dict(metadata=dict(unit_id=row['unit_id'],native_context_sha256='native',
        native_keys_sha256=receipt_hash(native['keys']),mapping_receipt_sha256=receipt_hash([report]),
        chain_fits=[report],donor_artifacts=[dict(chain='B',accession='acc',donor_id='donor',model_sha256=donor['metadata']['model_sha256'])]),
        arrays=dict(backbone=np.pad(shifted.reshape(3,12),((0,0),(0,2))),biological_side=np.ones(3),residue_source=np.array([1,2,1])))
    return row,native,frame,lambda acc:donor


def test_receipt_replay_preserves_backbone_and_does_not_label_artificial_B_shift(monkeypatch):
    row,native,frame,donor=fixture(monkeypatch)
    atoms=reconstruct(row,native,frame,donor)
    assert atoms[0]['N'][0]==5
    assert 'OE1' in atoms[0] and 'OE1' not in atoms[1]
    assert native['residues'][0]['N'][0]==0


@pytest.mark.parametrize('mutation',['receipt','backbone','donor','identity','provenance'])
def test_replay_rejects_stale_geometry_or_provenance(monkeypatch,mutation):
    row,native,frame,donor=fixture(monkeypatch)
    if mutation=='receipt':frame['metadata']['chain_fits'][0]['transform']['reference'][0]+=1
    if mutation=='backbone':frame['arrays']['backbone'][0,0]+=1
    if mutation=='donor':frame['metadata']['donor_artifacts'][0]['model_sha256']='wrong'
    if mutation=='identity':native['keys'][0][1]=99
    if mutation=='provenance':frame['arrays']['residue_source'][1]=1
    with pytest.raises(ValueError):reconstruct(row,native,frame,donor)


def test_biological_grouping_keeps_HL_and_multichain_antigen_together():
    row=dict(source='sabdab',chains=[dict(chain=c,side=s) for c,s in [('H','A'),('L','A'),('G','B'),('J','B')]])
    assert assembly_chains(row)=={'A':['H','L'],'B':['G','J']}
    row['source']='pkpdb'
    assert assembly_chains(row)=={'assembly':['H','L','G','J']}


def test_native_teacher_default_and_explicit_free_assembly_requests():
    assert requested_states(dict(mappings={s:{} for s in ['AB','A','B']}))==['AB','A','B']
    for states in [['A','B'],['assembly']]:
        assert requested_states(dict(states=states,mappings={s:{} for s in states}))==states
    for states in [[],['A','A'],['arbitrary']]:
        with pytest.raises(ValueError):requested_states(dict(states=states,mappings={'A':{}}))


def test_intentional_Fv_scope_end_is_not_a_teacher_C_terminus(monkeypatch):
    import afdb_v7_pkai_pilot as pilot
    class Prepared:
        def raw(self,uid):
            return {'metadata':{'result':{'true_termini':[
                dict(chain='H',number=1,insertion='',group='NTERM'),
                dict(chain='G',number=246,insertion='',group='CTERM')]}}}
    monkeypatch.setattr(pilot,'PREPARED',Prepared())
    # H111 is an intentional variable-domain endpoint, not a true terminus.
    native={'keys':[['H',1,''],['H',111,''],['G',246,'']]}
    assert pilot.real_termini(dict(source='sabdab',unit_id='sabdab:example'),native)=={
        ('H',1,'','NTERM'),('G',246,'','CTERM')}


def test_failure_and_control_audit_fields_survive_parquet_roundtrip(tmp_path):
    import pyarrow.parquet as pq
    from afdb_v7_pkai_pilot import outcomes_table
    rows=[dict(unit_id='ok',status='obtained'),dict(unit_id='bad',status='failed',error='atom identity'),
        dict(unit_id='control',status='obtained',native_control_shared_sites=5)]
    path=tmp_path/'results.parquet';pq.write_table(outcomes_table(rows),path)
    recovered={r['unit_id']:r for r in pq.read_table(path).to_pylist()}
    assert recovered['bad']['error']=='atom identity'
    assert recovered['control']['native_control_shared_sites']==5


def test_fragment_oxygen_removed_only_at_formed_bond_and_only_for_donor_atoms():
    from pkabench.afdb_labels import atom_array,remove_internal_donor_oxt
    keys=[['H',1,''],['H',2,''],['H',3,'']]
    residues=[{'N':np.array([i*4.,0,0]),'CA':np.array([i*4.+1.,0,0]),
        'C':np.array([i*4.+2.7,0,0]),'O':np.array([i*4.+2.7,1,0]),
        'OXT':np.array([i*4.+2.7,-1,0])} for i in range(3)]
    atoms=atom_array(residues,['ALA']*3,keys)
    fixed,removed=remove_internal_donor_oxt(atoms,keys,[1,1,0])
    assert [r['key'] for r in removed]==keys[:2]
    assert np.all(fixed.res_id[fixed.atom_name=='OXT']==3)
    np.testing.assert_array_equal(fixed.coord[fixed.atom_name!='OXT'],atoms.coord[atoms.atom_name!='OXT'])
    with pytest.raises(ValueError,match='not a removable AF donor'):
        remove_internal_donor_oxt(atoms,keys,[0,1,0])
    broken=atoms.copy();broken.coord[broken.res_id==2]+=[100,0,0]
    unchanged,removed=remove_internal_donor_oxt(broken,keys,[1,1,0])
    assert not removed and len(unchanged)==len(atoms)
