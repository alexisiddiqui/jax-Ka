import copy
import numpy as np
import pytest

from pkatrain.afdb_augmentation import MappingPolicy, fit_chain, choose_sides, qualify_geometry, assemble
from pkatrain.augmentation_store import ReleaseWriter
from pkatrain.production_alt import ReleaseSideStore, open_sources
from pkatrain.production_native import augmentation_guard


def residues(count=4, offset=(0, 0, 0)):
    result=[]
    for i in range(count):
        ca=np.array([3.8*i,0,0],np.float32)+offset
        result.append(dict(N=ca+[-1.2,.2,0],CA=ca,C=ca+[1.3,0,0],O=ca+[1.7,1,0]))
    return result


def test_mapping_preserves_native_scope_and_marks_native_fill_confidence():
    native=residues(4)
    prediction=[{k:np.asarray(v)+[3,4,1] for k,v in r.items()} for r in native[:3]]
    fit,report=fit_chain('AAAA',native,('AAA',prediction,np.full(3,85)),policy=MappingPolicy(coverage_min=.7))
    assert report['accepted'] and report['filled']==1
    assert np.sum(fit[2]==-1)==1 and np.sum(fit[1]==0)==1
    for original,rebuilt in zip(native,fit[0]):
        assert np.allclose(original['CA'],rebuilt['CA'],atol=1e-5)
    assert fit_chain('AAAA',native,('AAA',prediction,np.full(3,85)),antibody=True,policy=MappingPolicy(coverage_min=.7))[1]['reason']=='antibody_identity_or_scope'
    assert fit_chain('AAAA',native,('AAA',prediction,np.full(3,85)),policy=MappingPolicy(coverage_min=.7,fill_policy='reject'))[1]['reason']=='native_fill_forbidden'


def test_mismatched_clone_is_not_accepted_as_antibody():
    native=residues(20)
    donor=('A'*19+'G',native,np.full(20,95))
    _,general=fit_chain('A'*20,native,donor)
    assert general['accepted'] and general['mismatches']==1
    assert not fit_chain('A'*20,native,donor,antibody=True)[1]['accepted']


def test_glycine_mismatch_never_retains_a_fictitious_beta_carbon():
    native=residues(20);predicted=copy.deepcopy(native)
    for r in predicted:r['CB']=r['CA']+[0,0,1.5]
    fit,report=fit_chain('A'*19+'G',native,('A'*20,predicted,np.full(20,90)))
    assert report['accepted'] and 'CB' not in fit[0][-1]


def test_whole_antibody_side_stays_native_when_one_domain_is_missing():
    chains=[dict(chain_class='antibody',side='A'),dict(chain_class='antibody',side='A'),dict(chain_class='antigen',side='B')]
    selected,side,composition=choose_sides([object(),None,object()],chains,paired=True)
    assert selected==[False,False,True] and side==[0,1]
    assert composition=='A_native+B_af'


def test_unknown_antibody_role_assembly_cannot_substitute_only_one_chain():
    chains=[dict(chain_class='general_or_unresolved',side='assembly')]*2
    selected,ok,_=choose_sides([object(),None],chains,paired=False,atomic_assembly=True)
    assert selected==[False,False] and ok==[0]


def test_geometry_checks_seams_without_an_rmsd_or_surface_gate():
    native=np.asarray([[r[k] for k in ['N','CA','C','O']] for r in residues()])
    moved=native+np.array([50,30,20])
    assert qualify_geometry(native,moved,np.zeros(4))['accepted']
    moved[2:]+=10
    assert not qualify_geometry(native,moved,np.zeros(4))['accepted']


def test_free_view_does_not_require_a_valid_bound_partner_pose():
    bb=np.asarray([[r[k] for k in ['N','CA','C','O']] for r in residues(2)])
    native=np.concatenate([bb,bb+[0,6,0]])
    overlapping=np.concatenate([bb,bb]);chain=np.array([0,0,1,1])
    assert not qualify_geometry(native,overlapping,chain)['accepted']
    assert qualify_geometry(native,overlapping,chain,groups=[0,0,1,1])['accepted']


def test_biological_side_separation_keeps_heavy_light_contacts_and_native_labels():
    from pkanet.graph import geometry
    from pkatrain.site_graph_data import build_site_graph
    from jaxpropka.parameters import THREE_TO_INDEX
    atoms=residues()+residues(offset=(0,4,0))+residues(offset=(0,9,0))
    bb=np.asarray([[r[k] for k in ['N','CA','C','O']] for r in atoms],np.float32)
    chain=np.repeat(np.arange(3),4)
    nodes=np.zeros((12,24),np.float32);nodes[:,THREE_TO_INDEX['ASP']]=1;nodes[:,23]=1
    graph,_=geometry(bb,chain);graph.update(nodes=nodes,node_mask=np.ones(12,bool),query_residue=np.array([0],np.int32),query_group=np.array([0],np.int32))
    graph.update(build_site_graph(bb,chain,nodes,graph['query_residue'],graph['query_group']))
    graph['targets']=np.array([[4.],[5.]],np.float32);before=copy.deepcopy(graph)
    chains=[dict(chain=c,chain_class='antibody' if c!='G' else 'antigen',side='A' if c!='G' else 'B',residues=4) for c in ['H','L','G']]
    fits=[(atoms[i:i+4],np.ones(4,np.int8),np.full(4,90,np.float32)) for i in [0,4,8]]
    alt,report=assemble(graph,bb,chain,atoms,['ASP']*12,chains,fits,paired=True)
    assert report['reason']=='built'
    assert np.array_equal(alt['backbone'][:8,:12],bb[:8].reshape(8,12))
    assert np.allclose(alt['backbone'][8:,3],bb[8:,1,0]+1000)
    assert any(j>=4 and j<8 for j in alt['neighbors'][0][alt['edge_mask'][0]])
    assert not any(j>=8 for j in alt['neighbors'][0][alt['edge_mask'][0]])
    for key in graph:assert np.array_equal(graph[key],before[key])
    assert 'targets' not in alt


def test_sharded_adapter_checks_source_and_exposes_bound_frame_receipt(tmp_path):
    provenance=dict(kind='afdb-predicted-native-scope-v1',source='sabdab')
    with ReleaseWriter(tmp_path/'views',provenance) as writer:
        writer.add('sabdab:native',dict(unit_id='sabdab:native'),dict(nodes=np.ones((3,24),np.float32),alt_ok=np.ones(2,np.int8)))
        writer.finish(expected_ids=['sabdab:native'])
    store=ReleaseSideStore(tmp_path/'views')
    try:
        assert store.ids()==['native'] and store.complex('missing') is None
        assert store.complex('native')['_afdb_metadata']['frame_sha256']
    finally:store.close()
    entries=open_sources(str(tmp_path/'views'));entries[0][0].close()
    with ReleaseWriter(tmp_path/'bad',provenance) as writer:
        writer.add('pinder:native',{},dict(nodes=np.ones((1,24))));writer.finish()
    with pytest.raises(ValueError,match='Mixed source'):ReleaseSideStore(tmp_path/'bad')


def prediction_fixture():
    donors=[dict(donor_id='afdb:P12345:F1:v6',model_sha256='model')]
    row=dict(id='native',operational_role='train',native_coordinate_sha256='context')
    metadata=dict(unit_id='sabdab:native',native_context_sha256='context',frame_sha256='frame',donor_artifacts=donors,membership_sha256='membership',mapping_receipt_sha256='mapping')
    route=dict(recipient_unit_id='sabdab:native',recipient_context_sha256='context',donor_kind='prediction',
        prediction_policy='recipient-native-scope-v1',frame_sha256='frame',donor_artifacts=donors,membership_sha256='membership',mapping_receipt_sha256='mapping')
    policy=dict(schema_version=2,membership_sha256='membership',records={'views':{'native':route}},unit_roles={'sabdab:native':'train'})
    return row,metadata,route,policy


@pytest.mark.parametrize('field,expected',[('frame_sha256','augmentation_prediction_frame_mismatch'),('donor_artifacts','augmentation_prediction_donor_mismatch'),('membership_sha256','augmentation_prediction_membership_mismatch')])
def test_prediction_guard_binds_native_membership_model_and_frame(field,expected):
    row,metadata,route,policy=prediction_fixture()
    guard=augmentation_guard(dict(dataset='sabdab',augmentation_role_policy=policy),row)
    assert guard('views','native',None,{'_afdb_metadata':metadata}) is None
    metadata[field]='different'
    assert guard('views','native',None,{'_afdb_metadata':metadata})==expected


def test_prediction_guard_does_not_assign_a_split_to_afdb_artifacts():
    row,metadata,route,policy=prediction_fixture()
    assert augmentation_guard(dict(dataset='sabdab',augmentation_role_policy=policy),row)('views','native',None,{'_afdb_metadata':metadata}) is None
    policy['unit_roles']['sabdab:native']='validation'
    assert augmentation_guard(dict(dataset='sabdab',augmentation_role_policy=policy),row)('views','native',None,{'_afdb_metadata':metadata})=='augmentation_recipient_role_mismatch'


def test_typed_prediction_cannot_use_a_legacy_experimental_donor_receipt():
    row,metadata,route,policy=prediction_fixture()
    policy['schema_version']=1
    assert augmentation_guard(dict(dataset='sabdab',augmentation_role_policy=policy),row)('views','native',None,{'_afdb_metadata':metadata})=='unassessed_prediction_policy'


def test_api_failure_is_not_reported_as_missing_prediction(monkeypatch):
    from urllib.error import HTTPError
    from pkatrain import afdb_models as models
    def fail(url):raise HTTPError(url,503,'unavailable',{},None)
    monkeypatch.setattr(models,'_get',fail)
    assert models.retrieve('P12345',None,{})[0]['status']=='fetch_error'
    def absent(url):raise HTTPError(url,404,'missing',{},None)
    monkeypatch.setattr(models,'_get',absent)
    assert models.retrieve('P12345',None,{})[0]['status']=='confirmed_absent'
    def stale_coordinates(url):
        if '/api/' in url:return b'[{"uniprotAccession":"P12345","cifUrl":"https://alphafold.ebi.ac.uk/files/AF-P12345-F1-model_v6.cif"}]'
        raise HTTPError(url,404,'stale coordinate URL',{},None)
    monkeypatch.setattr(models,'_get',stale_coordinates)
    assert models.retrieve('P12345',None,{})[0]['status']=='fetch_error'


def test_community_prediction_keeps_its_actual_model_identity(tmp_path):
    import zipfile
    from pkatrain.afdb_models import retrieve
    path=tmp_path/'archive.zip';filename='AF-0000000212010275-model_v1.cif'
    with zipfile.ZipFile(path,'w') as archive:archive.writestr(filename,b'data_model\n#\n')
    receipt,data=retrieve('P03300',dict(status='ok',zip='archive.zip',file=filename,version='1',tool='ColabFold'),{'archive.zip':path})
    assert receipt['status']=='available' and data
    assert receipt['model_origin']=='community_prediction'
    assert receipt['prediction_tool']=='ColabFold'
    assert 'AF-0000000212010275' in receipt['donor_id']


def test_site_only_geometry_api_keeps_native_supervision_separate(tmp_path):
    from pkabench.runtime import digest
    from pkatrain import production_graphs as pg, production_loading as pl
    from pkatrain.production_alt import ALT_FIELDS, ALT_SITE_FIELDS
    from pkatrain.loading import BucketPolicy, LoaderConfig
    dimensions=(4,2,1,2,1); fields=pg.FIELDS['pkpdb'];arrays={}
    integer={'neighbors','query_residue','query_group','site_residue','site_type','site_neighbors','query_site'}
    for name in fields:
        dtype=np.int32 if name in integer else bool if name.endswith('mask') else np.float32
        arrays[name]=np.ones(pg.shape(name,*dimensions),dtype)
    arrays['labels'][:]=7.
    record=dict(id='native',split='train',n=4,k=2,q=1,s=2,sk=1,arrays_sha256=pg.arrays_digest(arrays,fields),
        operational_role='train',native_coordinate_sha256='context')
    out=pg.output(tmp_path,'pkpdb');out.mkdir(parents=True)
    (out/'ids.json').write_text('{"ids":[["native","train"]]}')
    pg._write_store(out,'pkpdb',[record],{k:v.dtype.str for k,v in arrays.items()},[pg.encode(arrays,fields)],{},1,fields=fields,data_kind='site_only')
    metadata=dict(unit_id='pkpdb:native',native_context_sha256='context',membership_sha256='membership',
        mapping_receipt_sha256='mapping',donor_artifacts=[dict(donor_id='afdb:P12345:F1:v6',model_sha256='model')])
    alternate={k:arrays[k].copy() for k in ALT_FIELDS+ALT_SITE_FIELDS};alternate['edge'][:]=5.;alternate['alt_ok']=np.ones(1,np.int8)
    path=tmp_path/'views'
    with ReleaseWriter(path,dict(kind='afdb-predicted-native-scope-v1',source='pkpdb')) as writer:
        row=writer.add('pkpdb:native',metadata,alternate);writer.finish()
    route=dict(recipient_unit_id='pkpdb:native',recipient_context_sha256='context',donor_kind='prediction',prediction_policy='recipient-native-scope-v1',
        membership_sha256='membership',mapping_receipt_sha256='mapping',donor_artifacts=metadata['donor_artifacts'],frame_sha256=row['sha256'])
    policy=BucketPolicy((8,),(2,))
    manifest=dict(dataset='pkpdb',data_kind='site_only',store=str(out/'store-v2'),store_verification_sha256=digest(out/'store-v2/verification.json'),
        records=[record],bucket_policy=policy.to_json(),capacities=policy.capacities([record]),
        augmentation_role_policy=dict(schema_version=2,membership_sha256='membership',unit_roles={'pkpdb:native':'train'},records={str(path):{'native':route}}))
    source=pl.source_from_manifest(manifest,config=LoaderConfig(workers=1),alternate=dict(store=str(path)))
    try:
        before=source.load(['native'])
        native,view,status=source.geometry_views(['native'])[0]
        assert status['used'] and np.all(view['edge'][:4,:2]==5)
        assert np.all(native['edge'][:4,:2]==1)
        assert 'labels' not in view and 'targets' not in view
        after=source.load(['native'])
        assert np.array_equal(before[1],after[1]) and before[1][0,0]==7
    finally:
        source.alt.store.close();source.close()
