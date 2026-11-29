import pytest
from masif_v7_pkpdb_qualify import source_failure


def test_diagnosed_source_failure_can_hold_features_without_changing_membership():
    assert source_failure(dict(stage='electrostatics',error='repair limit is set at 10%'))=='source_exceeds_existing_parse_repair_limit'
    assert source_failure(dict(stage='surface',error="KeyError: 'CD'",preflight=dict(missing_CCD_heavy_atoms=1)))=='source_missing_hydrogen_bond_reference_atoms'
    assert source_failure(dict(stage='surface',error="KeyError: 'unknown'",preflight=dict(missing_CCD_heavy_atoms=0))) is None


@pytest.mark.parametrize('error',['GPU queue failed','Permission denied','source input changed',
    'No space left on device','Out of memory','response timed out'])
def test_infrastructure_failures_cannot_be_silently_feature_held(error):
    assert source_failure(dict(stage='source_export',error=error,preflight=dict(status='export_failed'))) is None


@pytest.mark.parametrize('bad_transform',[None,'reflection','coordinate_drift'])
@pytest.mark.parametrize('legacy_group_recorded',[True,False])
def test_increment_relinks_old_split_without_changing_arrays_and_loads_complete_assembly(tmp_path,monkeypatch,bad_transform,legacy_group_recorded):
    import json
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import masif_v7_pkpdb_qualify as qa
    from pkatrain.augmentation_store import ReleaseWriter,AugmentationStore
    from pkatrain.masif_store import MaSIFStore
    from pkabench.runtime import atomic_json,digest
    from masif_v7_pkpdb_build import write_inventory,POLICY
    monkeypatch.setattr(qa,'require_compute',lambda **kwargs:None)
    profile=dict(checkpoint_sha256={},paper_runtime_sha256='runtime',preprocessing_profile='paper')
    def arrays(canonical):
        return dict(vertices=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,1.]],np.float32),
            faces=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]],np.int32),
            normals=np.ones((4,3),np.float32),owner=np.zeros(4,np.int32),
            descriptors=np.ones((4,80),np.float32),raw_features=np.zeros((4,4),np.float32),
            canonical_residue_ids=np.array([canonical],np.int32))
    fresh=dict(id='pkpdb:example/chain-1',unit_id='pkpdb:example',dataset='pkpdb',cid='example',
        state='chain-1',role='protein',split='val',group='published:1',n=1,unit_policy=POLICY,
        chain_indices=[1],source_chain_labels=['B'],expected_chains=2,canonical_residue_ids=[1],
        source_files_sha256={'structure':'a','defects.json':'b','receipt.json':'c'},
        preflight=dict(status='export_verified',native_export_sha256='pdb'))
    write_inventory(tmp_path/'inventory.json',[fresh],{})
    write_inventory(tmp_path/'canary.json',[fresh],{})
    receipt=dict(profile,status='complete',surface_policy='terminal-oxt-mesh-coverage-v2',
        reference_patches_checked=3,descriptor_max_reference_error=0.)
    if bad_transform:
        receipt['msms_atom_order_recovery']=[dict(rigid_sampling_transform=dict(
            rotation=np.diag([-1.,1.,1.]).tolist() if bad_transform=='reflection' else np.eye(3).tolist(),
            center=[0.,0.,0.],native_roundtrip_max_error_A=.1 if bad_transform=='coordinate_drift' else 0.))]
    with ReleaseWriter(tmp_path/'build/canary/fingerprints',{},zstd_level=1) as writer:
        writer.add(fresh['id'],dict(fresh,receipt=receipt,source=dict(pdb_sha256='pdb')),arrays(1),summary=fresh)
        writer.finish(expected_ids=[fresh['id']])
    atomic_json(tmp_path/'build/canary/report.json',dict(parents=[dict(id=fresh['id'],status='complete')]))
    legacy=tmp_path/'legacy'
    with ReleaseWriter(legacy,{},zstd_level=1) as writer:
        old=dict(id='old/chain-0000',dataset='pkpdb',cid='example',split='train',group='old-group',
            receipt=dict(profile,status='complete',surface_policy='original-v1'),source=dict(pdb_sha256='old-pdb'))
        if not legacy_group_recorded:del old['group']
        frame=writer.add(old['id'],old,arrays(0));writer.finish(expected_ids=[old['id']])
    reference=dict(surface_id='pkpdb:example/chain-0',source_store=str(legacy),
        original_surface_id=old['id'],source_manifest_sha256=digest(legacy/'manifest.json'),
        source_frame_sha256=frame['sha256'],native_export_sha256='old-pdb')
    pq.write_table(pa.Table.from_pylist([reference]),tmp_path/'reuse.parquet')
    specs=[dict(surface_id='pkpdb:example/chain-'+str(i),unit_id='pkpdb:example',state='chain-'+str(i),
        biological_scope='physical_protein_chain',canonical_residue_ids=[i],native_context_sha256='native',n_res=1)
        for i in [0,1]]
    atomic_json(tmp_path/'assembly-requirements.json',dict(parents=[dict(unit_id='pkpdb:example',id='example',
        operational_role='validation',group='published:1',canonical_residues=2)],surfaces=specs))
    atomic_json(tmp_path/'plan.json',dict(inventory_sha256=digest(tmp_path/'inventory.json'),
        requirements_sha256=digest(tmp_path/'assembly-requirements.json'),canary_sha256=digest(tmp_path/'canary.json'),
        shard_counts={},qualified_reuse_plan=str(tmp_path/'reuse.parquet'),scientific_profile=profile))
    if bad_transform:
        with pytest.raises(ValueError,match='recovery transform'):qa.qualify(tmp_path)
        assert not (tmp_path/'release').exists()
        return
    qa.qualify(tmp_path)
    result=json.loads((tmp_path/'qualification.json').read_text())
    assert result['status']=='passed' and result['covered_assemblies']==1 and result['reused_surfaces']==1
    with MaSIFStore(tmp_path/'release') as store:
        assert len(store.load_assembly('pkpdb','example',split='val')['units'])==2
        row=store.store.raw('pkpdb:example/chain-0')
        assert row['metadata']['split']=='val' and row['metadata']['group']=='published:1'
        assert row['metadata']['v7_reuse_reference']['original_split']=='train'
        assert row['metadata']['v7_reuse_reference']['original_group_recorded']==legacy_group_recorded
        assert row['metadata']['v7_reuse_reference']['original_group']==('old-group' if legacy_group_recorded else None)
        assert np.array_equal(row['arrays']['descriptors'],arrays(0)['descriptors'])
    with AugmentationStore(legacy) as store:
        assert store.raw(old['id'])['metadata']['split']=='train'
        assert ('group' in store.raw(old['id'])['metadata'])==legacy_group_recorded
