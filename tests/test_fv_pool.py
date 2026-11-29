"""Routing, immutable legacy reuse and side-aware whole-Fv release regressions."""
import json
from pathlib import Path

import numpy as np

from pkabench import fv_pool as fp
from pkatrain import production_graphs as pg,production_residue as pr


def test_rcsb_evidence_excludes_water_and_sulfate_sharing_donor_author(tmp_path,monkeypatch):
    import gzip
    import biotite.structure as struc
    from biotite.structure.io import pdbx
    from test_fv_labels import toy_atoms
    atoms=toy_atoms();water=struc.AtomArray(1);water.chain_id[:]='W';water.res_id[:]=201
    water.res_name[:]='HOH';water.atom_name[:]='O';water.element[:]='O';water.hetero[:]=True;water.coord[:]=[20,0,4]
    sulfate=struc.AtomArray(5);sulfate.chain_id[:]='S';sulfate.res_id[:]=301;sulfate.res_name[:]='SO4'
    sulfate.atom_name=np.array(['S','O1','O2','O3','O4']);sulfate.element=np.array(['S','O','O','O','O']);sulfate.hetero[:]=True
    sulfate.coord=np.array([[9,0,4],[10,0,4],[8,0,4],[9,1,4],[9,-1,4]])
    all_atoms=struc.concatenate([atoms,water,sulfate]);cif=pdbx.CIFFile();pdbx.set_structure(cif,all_atoms)
    cat=cif.block['atom_site'];labels=all_atoms.chain_id.astype(str)
    cat['label_asym_id']=pdbx.CIFColumn(labels)
    cat['auth_asym_id']=pdbx.CIFColumn(np.array(['L' if c in ['L','W','S'] else c for c in labels]))
    cat['label_entity_id']=pdbx.CIFColumn(np.array([{'H':'1','L':'2','G':'3','W':'4','S':'5'}[c] for c in labels]))
    cat['label_seq_id']=pdbx.CIFColumn(np.where(np.isin(labels,['H','L','G']),'1','.'))
    cif.block['entity_poly']=pdbx.CIFCategory({'entity_id':['1','2','3'],'type':['polypeptide(L)']*3,'pdbx_seq_one_letter_code_can':['D']*3})
    cif.block['struct_asym']=pdbx.CIFCategory({'id':['H','L','G','W','S'],'entity_id':['1','2','3','4','5']})
    cif.block['entity']=pdbx.CIFCategory({'id':['1','2','3','4','5'],'type':['polymer']*3+['water','non-polymer'],
        'pdbx_description':['heavy','light','antigen','water','sulfate']})
    assert fp.protein_label_chains(cif,['L'])==['L']
    assert fp.protein_label_chains(cif,['H','L','G'])==['G','H','L']
    (tmp_path/'rcsb').mkdir()
    with gzip.open(tmp_path/'rcsb/toy.cif.gz','wt') as f:cif.write(f)
    monkeypatch.setattr(fp,'FV',tmp_path)
    meta=dict(pdb_id='toy',chosen_own_family='H',assembly=dict(RCSB_partner_chain='L',RCSB_own_chain='H',RCSB_antigen_chain='G',
        transform=dict(rotation=np.eye(3).tolist(),translation=[0.,0.,0.])),
        provenance_residues=[dict(source=['L',1,''],output=['L',1,''],role='L')])
    evidence,components,unknown,ambiguous=fp.rcsb_evidence(meta)
    assert len(evidence['sequences'])==1 and evidence['sequences'][0]['chain']=='L'
    assert evidence['sequences'][0]['sequence']=='D' and evidence['sequences'][0]['sequence_source']=='entity_poly_canonical'
    assert all(r['key']==['L',1,''] for r in evidence['atoms'])
    assert unknown==0 and not ambiguous
    assert len(components)==1 and components[0]['name']=='SO4'
    assert not components[0]['in_selected_chain'] and components[0]['min_pair_distance']>0
    # Components remain in the raw environment and still mask nearby sites.
    np.testing.assert_allclose(components[0]['coordinates'],sulfate.coord)


def test_protein_label_projection_requires_polypeptide_L_entity():
    from biotite.structure.io import pdbx
    cif=pdbx.CIFFile();cif['test']=pdbx.CIFBlock()
    cif.block['entity_poly']=pdbx.CIFCategory({'entity_id':['1','2','3'],
        'type':['polypeptide(L)','polypeptide(D)','polyribonucleotide']})
    cif.block['atom_site']=pdbx.CIFCategory({'label_asym_id':['A','D','R','W','S'],
        'label_entity_id':['1','2','3','4','5'],'auth_asym_id':['L']*5})
    assert fp.protein_label_chains(cif,['L'])==['A']


def test_fv_routing_precedes_legacy_without_touching_v1(tmp_path):
    legacy=tmp_path/pg.PINDER/'entries/toy';legacy.mkdir(parents=True)
    (legacy/'AB.cif.gz').write_bytes(b'legacy')
    assert pg.source(tmp_path,pg.PINDER+'/entries/toy')==legacy
    fv=tmp_path/pg.PINDER_FV/'entries/toy';fv.mkdir(parents=True)
    (fv/'AB.cif.gz').write_bytes(b'whole-Fv')
    assert pg.source(tmp_path,pg.PINDER+'/entries/toy')==fv
    assert (legacy/'AB.cif.gz').read_bytes()==b'legacy'
    assert pg.source(tmp_path,'other/source')==tmp_path/'other/source'


def test_component_bound_is_conservative_for_union_of_contexts():
    rng=np.random.default_rng(31);query=rng.normal(size=(5,3))*9
    components=[rng.normal(size=(4,3))*5+[20,0,0],rng.normal(size=(3,3))*5-[20,0,0]]
    contexts=[]
    for comp in components:
        anchors=rng.normal(size=(13,3))*12
        distance=np.linalg.norm(anchors[:,None]-comp[None],axis=-1).min(1).round(1)
        contexts.append({'ligand':dict(points=anchors,distance=distance)})
    result=fp.component_lower_bounds(query,contexts)['ligand']
    truth=np.linalg.norm(query[:,None]-np.concatenate(components)[None],axis=-1).min()
    assert 0<=result<=truth
    assert result<=fp.component_lower_bounds(query,contexts[:1])['ligand']
    assert fp.component_lower_bounds(query,[{'ligand':dict(points=[],distance=[])}])['ligand']==0


def test_original_fv_labels_route_to_pinned_step1_geometry(tmp_path):
    import pytest
    from test_fv_training_sides import toy_folder
    from pkatrain.gqt_paired_pinder import _read_cif_gz
    folder,atoms=toy_folder(tmp_path)
    labels=tmp_path/pg.PINDER_FV/'entries/toy';labels.mkdir(parents=True)
    (labels/'sites.json').write_text('[]')
    fp.atomic_json(labels/'meta.json',dict(source_structure=str(folder/'AB.cif.gz'),source_structure_sha256=fp.digest(folder/'AB.cif.gz')))
    assert pg.source(tmp_path,pg.PINDER+'/entries/toy')==labels
    np.testing.assert_array_equal(_read_cif_gz(labels/'AB.cif.gz').coord,atoms.coord)
    meta=fp.read(labels/'meta.json');meta['source_structure_sha256']='wrong';fp.atomic_json(labels/'meta.json',meta)
    with pytest.raises(ValueError,match='provenance'):_read_cif_gz(labels/'AB.cif.gz')


def test_merged_source_groups_and_all_known_uniprots_guard_quartets(tmp_path):
    p=tmp_path/'pool.tsv'
    fp.write_tsv(p,[dict(id='whole-Fv',stratum='Ab/Ag',group='g1',side_a='0',
        source_groups=json.dumps(['g1','g2']),uniprots=json.dumps(['UNDEFINED','P12345','P67890']))])
    m=pr.chain_metadata(p)['whole-Fv'];assert m[:2]==(pr.STRATA['Ab/Ag'],0)
    assert pr.chain_guard(m,(2,0,'g2',('UNDEFINED','OTHER')))=='group'
    assert pr.chain_guard(m,(2,0,'g3',('P67890','OTHER')))=='uniprot'
    assert pr.chain_guard(m,(2,0,'g3',('UNDEFINED','OTHER'))) is None
    # The legacy string-group path and unknown-UniProt exception are unchanged.
    assert pr.chain_guard((2,0,'g1',('UNDEFINED','P1')),(2,0,'g2',('UNDEFINED','P2'))) is None


def test_contacts_ignore_atoms_whose_residue_is_absent_from_topology(tmp_path,monkeypatch):
    import biotite.structure as struc
    from test_fv_training_sides import toy_folder
    from pkatrain import production_aux as pa,gqt_paired_pinder as gp
    from jaxpropka import topology
    folder,atoms=toy_folder(tmp_path);raw,_=pg._pinder_one(tmp_path,'toy','train')
    class Store:
        def raw(self,cid):return raw
        def close(self):pass
    monkeypatch.setattr(pa,'ProductionStore',lambda path:Store())
    baseline=pa._scores_one((tmp_path,'toy','unused'))
    # Model a topology that omits an unsupported residue. It must not become
    # an extra partner contact or index the last side via an accidental -1.
    extra=atoms[:9].copy();extra.res_id[:]=999;extra.res_name[:]='UNK';extra.chain_id[:]='H'
    load=topology.load_topology
    monkeypatch.setattr(topology,'load_topology',lambda atoms,**kw:load(atoms,ignore_nonprotein=True,**kw))
    monkeypatch.setattr(gp,'_read_cif_gz',lambda path:struc.concatenate([atoms,extra]))
    result=pa._scores_one((tmp_path,'toy','unused'))
    np.testing.assert_array_equal(result[1],baseline[1]);assert result[2]==baseline[2]


def test_merge_table_copies_legacy_float_bits_and_adds_side_codes(tmp_path):
    source=tmp_path/'source';table=source/'residue-rsa-v1';table.mkdir(parents=True)
    ids=['old','new'];(table/'ids.json').write_text(json.dumps(ids));(table/'verification.json').write_text('{}')
    for field,value in dict(offsets=[0,2,5],pair_offsets=[0,1,2],chain=[0,1,0,1,2],
        side=[0,1,0,0,1],rsa=np.arange(10,dtype=np.float32).reshape(5,2),pair_i=[0,0],pair_j=[1,2],pair_d=[4.,5.]).items():
        np.save(table/(field+'.npy'),value)
    dest=tmp_path/'merged';dest.mkdir()
    fp.merge_table(dest,'residue-rsa-v1',[{'id':'new'},{'id':'old'}],{c:source for c in ids})
    assert np.load(dest/'residue-rsa-v1/side.npy').tolist()==[0,0,1,0,1]
    expected=np.r_[np.arange(10,dtype=np.float32).reshape(5,2)[2:],np.arange(10,dtype=np.float32).reshape(5,2)[:2]]
    assert np.load(dest/'residue-rsa-v1/rsa.npy').tobytes()==expected.tobytes()
    assert json.loads((dest/'residue-rsa-v1/verification.json').read_text())['free_unit']=='side'


def test_install_reconstructs_exact_compressed_blocks_in_new_release(tmp_path):
    import hashlib
    import pytest
    base=tmp_path/'original';out=tmp_path/'release';delta=out/'delta';delta.mkdir(parents=True)
    target=pg.output(out/'runtime','pinder');(target/'store-v2').mkdir(parents=True)
    for dataset in ['pkpdb','benchmark-val','pinder']:
        path=pg.output(base,dataset);path.mkdir(parents=True);(path/'manifest-v1.json').write_text('{}')
    bs=pg.output(base,'pinder')/'store-v2';bs.mkdir();(bs/'verification.json').write_text('{"passed":true}')
    (bs/'records.bin').write_bytes(b'unchanged-base');(delta/'records.bin').write_bytes(b'new-Fv')
    expected=b'base'+b'new-Fv'+b'unchanged'
    fp.atomic_json(delta/'reconstruction.json',dict(base_verification_sha256=fp.digest(bs/'verification.json'),
        delta_sha256=fp.digest(delta/'records.bin'),records_sha256=hashlib.sha256(expected).hexdigest(),
        blocks=[['base',10,4],['delta',0,6],['base',0,9]]))
    (target/'manifest-v1.json').write_text('{"store":"old-store","pool":"old-pool"}')
    fp.install(out,base)
    assert (target/'store-v2/records.bin').read_bytes()==expected
    assert (bs/'records.bin').read_bytes()==b'unchanged-base'
    assert (target.parent/'pkpdb').resolve()==pg.output(base,'pkpdb')
    assert json.loads((target/'manifest-v1.json').read_text())['store']==str(target/'store-v2')
    with pytest.raises(FileExistsError):fp.install(out,base)


def test_file_copy_certifies_sources_order_and_readback(tmp_path):
    import hashlib
    import pytest
    out=tmp_path/'release';(out/'work').mkdir(parents=True)
    source=tmp_path/'old-store';source.mkdir();(source/'records.bin').write_bytes(b'original-records')
    fp.atomic_json(source/'verification.json',dict(passed=True,files={'records.bin':fp.digest(source/'records.bin')}))
    fp.atomic_json(out/'work/copy-blocks.json',dict(sources={str(source):fp.digest(source/'verification.json')},
        blocks=[[str(source/'records.bin'),9,7],[str(source/'records.bin'),0,8]]))
    fp.atomic_json(out/'work/manifest-planned.json',dict(store='new-store'))
    dest=pg.output(out/'runtime','pinder')/'store-v2';dest.mkdir(parents=True)
    (dest/'metadata.json').write_text('{}')
    fp.copy_payload(out)
    assert (dest/'records.bin').read_bytes()==b'recordsoriginal'
    check=fp.read(dest/'verification.json');assert check['passed'] and check['records_checked']==2
    assert check['files']['records.bin']==hashlib.sha256(b'recordsoriginal').hexdigest()
    assert fp.read(dest.parent/'manifest-v1.json')['store_verification_sha256']==fp.digest(dest/'verification.json')
    assert (source/'records.bin').read_bytes()==b'original-records'
    with pytest.raises(FileExistsError):fp.copy_payload(out)


def test_curated_receipt_separates_teacher_provenance_and_current_readiness(tmp_path):
    folder=tmp_path/'fv-build'/fp.FV_REL/'entries/unit';folder.mkdir(parents=True)
    for name in ['AB.cif.gz','labels.json','sites.json','input_atom_mask.json.gz']:(folder/name).write_bytes(name.encode())
    teacher={'sites.json':'old-mask-hash','teacher-inputs.tar.gz':'immutable-teacher-archive-hash'}
    fp.atomic_json(folder/'meta.json',dict(outputs=teacher,training_enabled=False,partner_is_side={'H':'A','L':'A','G':'B'}))
    row=dict(id='unit',eligible=True,splits=['train'],source_hashes={})
    fp.curated_metadata(tmp_path,row);meta=fp.read(folder/'meta.json')
    assert meta['training_enabled'] and not meta['evaluation_enabled']
    assert meta['source_teacher_outputs']==teacher and not meta['source_teacher_training_enabled']
    assert all(fp.digest(folder/name)==sha for name,sha in meta['outputs'].items())
    assert fp.read(folder/'curation.json')['source_hashes']['meta.json']==fp.digest(folder/'meta.json')
    row['eligible']=False;fp.curated_metadata(tmp_path,row);meta=fp.read(folder/'meta.json')
    assert not meta['training_enabled'] and meta['source_teacher_outputs']==teacher


def test_fv_leak_rule_allows_light_similarity_but_rejects_exact_light():
    pair=dict(id='reference-antibody',H='heavy-ref',L='light-ref')
    result=fp.fv_leak_components({}, {'light-ref':{}}, [pair])
    assert not result['drop'] and not result['paired']
    assert fp.fv_leak_components({}, {}, [pair],exact_light=True)['drop']
    assert fp.fv_leak_components({'heavy-ref':{}},{},[pair])['drop']


def test_paired_hits_require_same_antibody_reference():
    pairs=[dict(id='first',H='H1',L='L1'),dict(id='second',H='H2',L='L2')]
    independent=fp.fv_leak_components({'H1':{}},{'L2':{}},pairs)
    assert independent['heavy'] and independent['drop'] and not independent['paired']
    joint=fp.fv_leak_components({'H1':{}},{'L1':{}},pairs)
    assert [p['id'] for p in joint['paired']]==['first']


def test_per_reference_cdr_hits_match_existing_v5_thresholds():
    helper=fp.v5_helpers()
    def domain(letters,kind='H'):
        return dict(type=kind,cdr1={(27,''):'A'},cdr2={(56,''):'A'},
                    cdr3={(105+i,''):aa for i,aa in enumerate(letters)})
    sequences={'query':'query','boundary':'boundary','below':'below','wrong-type':'wrong-type'}
    numbered={fp.skey('query'):[domain('AAAAAAAAAA')],fp.skey('boundary'):[domain('AAAAAAAAAB')],
        fp.skey('below'):[domain('AAAAAAABBB')],fp.skey('wrong-type'):[domain('AAAAAAAAAA','L')]}
    refs={'boundary','below','wrong-type'}
    hits=fp.cdr_hits('query',refs,numbered,helper)
    assert set(hits)=={fp.skey('boundary')}
    assert helper.CdrScreen(numbered,refs).nearest('query')['leak']==bool(hits)


def test_sealed_delta_reconstructs_frames_without_full_payload_copy(tmp_path):
    import hashlib
    out=tmp_path/'release';(out/'work').mkdir(parents=True)
    base=out/'inputs/base-pinder/store-v2';new=tmp_path/'new-fv/store-v2'
    for p,b in [(base,b'base-frame'),(new,b'new-Fv-frame')]:
        p.mkdir(parents=True);(p/'records.bin').write_bytes(b)
        fp.atomic_json(p/'verification.json',dict(passed=True,files={'records.bin':fp.digest(p/'records.bin')}))
    plan=dict(sources={str(p):fp.digest(p/'verification.json') for p in [base,new]},
        blocks=[[str(base/'records.bin'),0,10],[str(new/'records.bin'),0,12]])
    fp.atomic_json(out/'work/copy-blocks.json',plan);fp.atomic_json(out/'work/manifest-planned.json',dict(dataset='pinder'))
    dest=pg.output(out/'runtime','pinder')/'store-v2';dest.mkdir(parents=True);(dest/'metadata.json').write_text('{}')
    fp.seal_delta(out)
    assert not (dest/'records.bin').exists()
    assert (out/'delta/records.bin').read_bytes()==b'new-Fv-frame'
    recipe=fp.read(out/'delta/reconstruction.json')
    assert recipe['blocks']==[['base',0,10],['delta',0,12]]
    assert recipe['records_sha256']==hashlib.sha256(b'base-framenew-Fv-frame').hexdigest()
    assert fp.read(dest/'verification.json')['files']['records.bin']==recipe['records_sha256']
