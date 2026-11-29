import copy
import json
import pytest
from masif_v7_pkpdb_build import write_inventory,load_inventory,POLICY
from pkabench.runtime import digest


def unit():
    return dict(id='pkpdb:example/Ab',unit_id='pkpdb:example',dataset='pkpdb',cid='example',
        state='Ab',role='Ab',split='val',native_source_split='train',group='published:10',
        n=4,canonical_residue_ids=[0,1,4,5],chain_indices=[0,2],source_chain_labels=['H','L'],
        expected_chains=4,unit_policy=POLICY,source_files_sha256={'structure':'a','defects.json':'b','receipt.json':'c'})


def test_v7_inventory_preserves_current_role_and_original_chain_indices(tmp_path):
    path=tmp_path/'views.json';source=tmp_path/'membership';source.write_text('frozen v7')
    write_inventory(path,[unit()],{str(source):digest(source)})
    rows,_=load_inventory(path,'val')
    assert rows[0]['split']=='val' and rows[0]['native_source_split']=='train'
    assert rows[0]['chain_indices']==[0,2] and rows[0]['source_chain_labels']==['H','L']
    assert load_inventory(path,'train')[0]==[]
    source.write_text('changed')
    with pytest.raises(ValueError,match='changed'):load_inventory(path)


@pytest.mark.parametrize('field,value',[
    ('split','test'),('canonical_residue_ids',[0,1,1,5]),('chain_indices',[0,0]),
    ('source_chain_labels',['H']),('unit_id','pkpdb:different')])
def test_v7_inventory_rejects_role_or_physical_scope_changes(tmp_path,field,value):
    path=tmp_path/'views.json';row=unit();row[field]=value
    write_inventory(path,[row],{})
    with pytest.raises(ValueError):load_inventory(path)


def test_canary_retry_overlay_pins_original_failure_and_new_output(tmp_path):
    from masif_v7_pkpdb_build import canary_build_path
    original=tmp_path/'build/canary';original.mkdir(parents=True)
    (original/'report.json').write_text('original evidence')
    target=tmp_path/'recovered';(target/'fingerprints').mkdir(parents=True)
    (target/'report.json').write_text('recovered evidence')
    (target/'fingerprints/manifest.json').write_text('new frames')
    marker=dict(path=str(target),original_report_sha256=digest(original/'report.json'),
        report_sha256=digest(target/'report.json'),manifest_sha256=digest(target/'fingerprints/manifest.json'))
    (tmp_path/'canary-build-override.json').write_text(json.dumps(marker))
    assert canary_build_path(tmp_path)==target
    (original/'report.json').write_text('changed')
    with pytest.raises(ValueError,match='evidence changed'):canary_build_path(tmp_path)


def test_canary_infrastructure_failure_cannot_be_approved_as_source_hold(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import masif_v7_pkpdb_build as build
    monkeypatch.setattr(build,'require_compute',lambda **kwargs:None)
    write_inventory(tmp_path/'canary.json',[unit()],{})
    path=tmp_path/'build/canary';path.mkdir(parents=True)
    data=dict(counts={'failed':1},parents=[dict(id=unit()['id'],status='failed',stage='surface',error='GPU response timed out')])
    (path/'report.json').write_text(json.dumps(data))
    (tmp_path/'plan.json').write_text(json.dumps(dict(canary_sha256=digest(tmp_path/'canary.json'))))
    (tmp_path/'canary-approved-holds.json').write_text(json.dumps(dict(source_report_sha256=digest(path/'report.json'),
        inventory_sha256=digest(tmp_path/'canary.json'),holds={unit()['id']:dict(reason='native_mesh_quality_failed')})))
    with pytest.raises(ValueError,match='cannot be feature-held'):build.qualify_canary(SimpleNamespace(root=tmp_path))
