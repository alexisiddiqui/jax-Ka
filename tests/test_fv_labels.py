"""Structural teacher states must separate by side while retaining H-L context."""
import json
from pathlib import Path

import numpy as np

from pkabench.fv_labels import SIDES,export_states,make_sites,terminal_sites,identical_residue


def toy_atoms():
    import biotite.structure as struc
    names=['N','CA','C','O','CB','CG','OD1','OD2','OXT']
    atoms=struc.AtomArray(3*len(names))
    atoms.chain_id=np.repeat(['H','L','G'],len(names));atoms.res_id[:]=1
    atoms.res_name[:]='ASP';atoms.atom_name=np.tile(names,3)
    atoms.element=np.tile(['N','C','C','O','C','C','O','O','O'],3)
    # H-L contact is much closer than either chain's antigen contact.
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],[2.,1.,0.],
        [1.,-1.,0.],[1.,-2.,0.],[0.,-3.,0.],[2.,-3.,0.],[3.,0.,0.]])
    atoms.coord=np.concatenate([xyz,xyz+[0.,0.,4.],xyz+[30.,0.,0.]])
    return atoms


def test_teacher_free_fv_contains_both_antibody_chains(tmp_path):
    a=toy_atoms();real={(c,1,'',g) for c in ['H','L','G'] for g in ['NTERM','CTERM']}
    mappings,texts=export_states(a,real,tmp_path)
    assert {r[2] for r in mappings['A']['residues']}=={'H','L'}
    assert {r[2] for r in mappings['B']['residues']}=={'G'}
    assert len(mappings['A']['termini'])==4 and len(mappings['AB']['termini'])==6
    for state,text in texts.items():
        assert 'NTR' in text and 'CTR' in text
        assert len([l for l in text.splitlines() if l.startswith('ATOM')])==(27 if state=='AB' else 18 if state=='A' else 9)


def test_site_interface_excludes_hl_contacts_and_masks_stay_disabled():
    a=toy_atoms();sites=make_sites(a,set(),set())
    assert len(sites)==3
    assert all(s['partner_distance_A']>20 and not s['interface'] for s in sites)
    assert [s['partner'] for s in sites]==['A','A','B']
    assert all(not s['train_mask'] and not s['eval_mask'] for s in sites)
    assert sites[0]['rsa_free']<=sites[0]['rsa_bound']  # Ag is distant; H-L remains in free Fv.


def test_artificial_gap_ends_are_never_converted_to_teacher_termini(tmp_path):
    runtime=tmp_path/'runtime';rid='original';donor='donor'
    for name,chain in [(rid,'oldH'),(donor,'oldL')]:
        folder=runtime/'pretraining/pinder-pkai-v1/entries'/name;folder.mkdir(parents=True)
        sites=[dict(chain=chain,resnum=1,icode='',group='NTERM'),dict(chain=chain,resnum=1,icode='',group='CTERM')]
        (folder/'sites.json').write_text(json.dumps(sites))
        import gzip
        with gzip.open(folder/'input_atom_mask.json.gz','wt') as f:json.dump({'artificial_terminal_keys':[[chain,1,'']] if name==rid else []},f)
    metadata=dict(chosen_source_record=rid,chosen_own_family='H',source_kind='pinder-partner-antigen',
        alias_residue_maps={rid:dict(parts={'H':[dict(original=['oldH',1,''],output=['H',1,''])]})},
        assembly=dict(partner_entry=donor),provenance_residues=[dict(source=['oldL',1,''],output=['L',1,''],role='L')])
    real,known=terminal_sites(runtime,tmp_path,metadata,{})
    assert real=={('L',1,'','NTERM'),('L',1,'','CTERM')}
    assert ('H',1,'','NTERM') in known and ('H',1,'','NTERM') not in real


def test_geometry_identity_checks_chemistry_and_every_heavy_atom():
    a=toy_atoms()[:9];b=a.copy();b.chain_id[:]='renamed'
    assert identical_residue(a,b)
    b.coord[-1,0]+=.01
    assert not identical_residue(a,b)
    b=a.copy();b.atom_name[-1]='missing_OXT'
    assert not identical_residue(a,b)


def test_recovered_pyroglutamate_is_not_converted_into_a_free_n_terminus(tmp_path):
    import gzip
    runtime=tmp_path/'runtime';folder=runtime/'pretraining/pinder-pkai-v1/entries/original';folder.mkdir(parents=True)
    (folder/'sites.json').write_text('[]')
    with gzip.open(folder/'input_atom_mask.json.gz','wt') as f:json.dump({'artificial_terminal_keys':[]},f)
    structures=tmp_path/'structures';(structures/'rcsb').mkdir(parents=True)
    with gzip.open(structures/'rcsb/test.cif.gz','wt') as f:
        f.write('data_test\nloop_\n_entity_poly.entity_id\n_entity_poly.pdbx_seq_one_letter_code_can\n1 QAAAAAAAAAD\nloop_\n_atom_site.auth_asym_id\n_atom_site.label_entity_id\nL 1\n')
    atoms=toy_atoms()[9:18];atoms.res_name[:]='PCA'
    last=toy_atoms()[9:18];last.res_id[:]=11
    # Enough exact interior anchors satisfy the 90% observed coverage gate.
    res={('L',1,''):atoms}
    for i in range(2,11):
        a=toy_atoms()[9:18];a.res_name[:]='ALA';a.res_id[:]=i;res['L',i,'']=a
    res['L',11,'']=last
    metadata=dict(chosen_source_record='original',chosen_own_family='H',source_kind='rcsb-sequence-kabsch',
        alias_residue_maps={'original':dict(parts={'H':[],'Ag':[]})},pdb_id='test',assembly=dict(RCSB_partner_chain='L'))
    real,known=terminal_sites(runtime,structures,metadata,res)
    assert ('L',1,'','NTERM') not in real
    assert ('L',11,'','CTERM') in real


def test_archived_teacher_states_replay_all_atoms_through_terminal_splits(tmp_path):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    from fv_label_verify import replay_state
    a=toy_atoms();real={(c,1,'',g) for c in ['H','L','G'] for g in ['NTERM','CTERM']}
    mappings,texts=export_states(a,real,tmp_path)
    for state in ['AB','A','B']:
        result=replay_state(texts[state].encode(),mappings[state],a,state)
        assert result['chains']==(['G','H','L'] if state=='AB' else ['H','L'] if state=='A' else ['G'])
        assert result['max_atom_displacement_A']==0
    import pytest
    with pytest.raises(ValueError,match='dropped atoms'):
        replay_state(texts['B'].encode(),mappings['B'],a,'A')
