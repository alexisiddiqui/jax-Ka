import copy

import numpy as np
import pytest

from masif_paper_runtime import PROFILE
from masif_surface_quality import SURFACE_POLICY
from sabdab_v7_masif_build import check_surface, choose_canary


def frame():
    item = dict(id='sabdab/test/A', dataset='sabdab', cid='test', split='train', state='A',
        group='operational-group', prepared_unit={'native_coordinate_sha256': 'context'}, canonical_residue_ids=[0, 1])
    arrays = dict(vertices=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], np.float32),
        faces=np.array([[0,1,2],[0,3,1],[0,2,3],[1,3,2]], np.int32),
        normals=np.ones((4,3), np.float32), raw_features=np.ones((4,4), np.float32),
        descriptors=np.ones((4,80), np.float32), owner=np.array([0,0,1,1], np.int32),
        canonical_residue_ids=np.array([0,1], np.int32))
    receipt=dict(status='complete', preprocessing_profile=PROFILE, surface_policy=SURFACE_POLICY,
        checkpoint_sha256='checkpoint', paper_runtime_sha256='runtime', reference_patches_checked=3,
        descriptor_max_reference_error=1e-6)
    return item, dict(metadata=dict(item, receipt=receipt), arrays=arrays)


def test_complete_native_surface_passes_geometry_and_reference_checks():
    item, record = frame()
    assert check_surface(item, record, 'checkpoint', 'runtime')['metrics']['boundary_edges'] == 0


@pytest.mark.parametrize('defect', ['source-context', 'role', 'reference', 'canonical', 'nan', 'empty-fingerprint'])
def test_invalid_native_surface_cannot_enter_release(defect):
    item, record = frame()
    if defect == 'source-context': record['metadata']['prepared_unit'] = {'native_coordinate_sha256': 'other'}
    elif defect == 'role': record['metadata']['split'] = 'val'
    elif defect == 'reference': record['metadata']['receipt']['descriptor_max_reference_error'] = .1
    elif defect == 'canonical': record['arrays']['canonical_residue_ids'][:] = [2,3]
    elif defect == 'nan': record['arrays']['raw_features'][0,0] = np.nan
    elif defect == 'empty-fingerprint': record['arrays']['descriptors'][0] = 0
    with pytest.raises(ValueError): check_surface(item, record, 'checkpoint', 'runtime')


def test_canary_retains_whole_partners_and_four_large_cases():
    views = []
    for i in range(40):
        cid = f'{i:03d}'
        for state in ['A', 'B']:
            n = 1100 + i if i < 8 and state == 'B' else 200 + i
            views.append(dict(cid=cid, id=f'sabdab/{cid}/{state}', n=n, split='train' if i % 2 else 'val'))
    selected = choose_canary(views, set())
    assert len(selected) == 32
    assert sum(v['n'] > 1024 for v in selected) == 4
    assert all(sum(v['cid'] == cid for v in selected) == 2 for cid in {v['cid'] for v in selected})


@pytest.mark.parametrize('defect', ['reflection', 'coordinate-drift'])
def test_rigid_retry_cannot_reflect_the_protein_or_change_native_geometry(defect):
    item, record = frame()
    transform=dict(rotation=np.eye(3).tolist(),center=[0.,0.,0.],native_roundtrip_max_error_A=1e-12)
    record['metadata']['receipt']['msms_atom_order_recovery']=[dict(rigid_sampling_transform=transform)]
    assert check_surface(item,record,'checkpoint','runtime')['id']==item['id']
    if defect=='reflection':transform['rotation'][0][0]=-1.
    else:transform['native_roundtrip_max_error_A']=.01
    with pytest.raises(ValueError,match='sampling transform'):
        check_surface(item,record,'checkpoint','runtime')
