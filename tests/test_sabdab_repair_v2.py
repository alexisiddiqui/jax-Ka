"""V2 keeps raw cache bytes and changes supervision only at the loader boundary."""
import hashlib
import numpy as np
import pytest
from pkatrain.production_loading import PinderSource
from pkatrain.augmentation_store import ReleaseWriter,AugmentationStore
from sabdab_v7_repair_v2_finalize import copy_record,blob


def source(option):
    s=PinderSource.__new__(PinderSource);s.exclude_rebuilt_site_labels=option;return s


def test_rebuilt_and_modelled_sites_have_both_paired_labels_masked():
    row=dict(q=4,query_functional_atoms_rebuilt=[False,True,False,False],query_modelled_residue=[False,False,True,False])
    original=np.array([True,True,True,True,False,False]);saved=original.copy()
    mask=source(True)._repair_label_mask(row,original)
    assert mask.tolist()==[True,False,False,True,False,False]
    assert np.array_equal(original,saved)
    # This is the shared query loss mask for both AB and own-free outputs.
    assert source(False)._repair_label_mask(row,original) is original


def test_bad_provenance_cannot_silently_unmask_queries():
    row=dict(q=2,query_functional_atoms_rebuilt=[True],query_modelled_residue=[False,False])
    with pytest.raises(ValueError,match='query inventory'):source(True)._repair_label_mask(row,np.ones(4,bool))


def test_frame_copy_keeps_native_bytes_and_external_tier(tmp_path):
    with ReleaseWriter(tmp_path/'old',dict(test=True),zstd_level=1) as w:
        w.add('native',dict(sites=[dict(train_mask=False)],labels={'pkai':3.14}),dict(xyz=np.array([[1.,2.,3.]],np.float32)),summary=dict(status='qualified'))
        w.finish(expected_ids=['native'])
    old=AugmentationStore(tmp_path/'old')
    with ReleaseWriter(tmp_path/'v2',dict(test=True),zstd_level=1) as w:
        copy_record(w,old,old.rows[0],dict(status='qualified',repair_tier='native'))
        w.finish(expected_ids=['native'])
    new=AugmentationStore(tmp_path/'v2')
    assert blob(old,old.rows[0])==blob(new,new.rows[0])
    assert old.rows[0]['sha256']==new.rows[0]['sha256']
    assert old.raw('native')['metadata']==new.raw('native')['metadata']
    assert new.rows[0]['summary']['repair_tier']=='native'
    new.close();old.close()
