import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pkatrain.augmentation_store import ReleaseWriter, AugmentationStore, encode, finalize_workers
from pkabench.runtime import digest


def test_worker_compressed_frames_validate_identity_and_roundtrip(tmp_path):
    frame,size=encode(dict(parent='native',source='pinder'),dict(backbone=np.ones((2,14),np.float32)),zstd_level=1)
    with ReleaseWriter(tmp_path/'release',{},zstd_level=1) as writer:
        with pytest.raises(ValueError,match='identity'):writer.add_encoded('wrong',frame,size)
        with pytest.raises(ValueError,match='size'):writer.add_encoded('native',frame,size+1)
        writer.add_encoded('native',frame,size)
        with pytest.raises(ValueError,match='duplicate'):writer.add_encoded('native',frame,size)
        writer.finish(expected_ids=['native'])
    with AugmentationStore(tmp_path/'release') as store:
        assert store.raw('native')['arrays']['backbone'].shape==(2,14)


def test_full_publication_checks_callback_order_and_prediction_provenance(tmp_path):
    from afdb_v7_release import validate_frame
    uid='pinder:native';context='context';membership='membership';policy='policy'
    donors=[dict(chain='A',donor_id='afdb:P12345:F1:v6',model_sha256='model')]
    metadata=dict(unit_id=uid,native_context_sha256=context,membership_sha256=membership,
        policy_sha256=policy,mapping_receipt_sha256='mapping',donor_artifacts=donors)
    arrays=dict(nodes=np.ones((2,24),np.float32),backbone=np.ones((2,14),np.float32),
        query_residue=np.array([0],np.int32),alt_ok=np.ones(2,np.int8))
    output=tmp_path/'release';worker=output/'workers/0000'
    with ReleaseWriter(worker,{},zstd_level=1) as writer:
        indexed=writer.add(uid,metadata,arrays);writer.finish()
    outcome=dict(frame_sha256=indexed['sha256'],mapping_receipt_sha256='mapping',donors_json=json.dumps(donors))
    expected={uid:dict(unit_id=uid,id='native',source='pinder',native_context_sha256=context,
        operational_role='train',n_res=2,expected_dims={'q':1},_outcome=outcome)}
    finalize_workers(output,[worker],{},expected_ids=[uid],check_record=validate_frame(expected,dict(membership_sha256=membership,policy_sha256=policy)))
    with AugmentationStore(output) as store:
        assert store.raw(uid)['metadata']['unit_id']==uid


def test_release_requires_authorization_and_frozen_inputs(tmp_path):
    from afdb_v7_release import checked_run,pin_queries
    path=tmp_path/'run.json';path.write_text(json.dumps(dict(full_release_authorized=False)))
    with pytest.raises(ValueError,match='authorisation'):checked_run(tmp_path)
    entry=tmp_path/'runtime/pretraining/pkpdb-full-v1/entries/native';entry.mkdir(parents=True)
    for name in ['sites.json','environment.json']:(entry/name).write_text('{}')
    row=pin_queries((dict(source='pkpdb',id='native',input_pins=[]),str(tmp_path/'runtime')))
    assert len(row['input_pins'])==2
    pins={p['path']:p['sha256'] for p in row['input_pins']}
    path.write_text(json.dumps(dict(full_release_authorized=True,input_pins=pins)))
    assert checked_run(tmp_path)['full_release_authorized']
    (entry/'sites.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='input changed'):checked_run(tmp_path)


def test_model_client_obeys_retry_after_without_long_individual_sleeps(monkeypatch):
    from pkatrain import afdb_models as models
    from urllib.error import HTTPError
    clock=[0.];calls=[];sleeps=[]
    def sleep(delay):sleeps.append(delay);clock[0]+=delay
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,size):return b'payload'
    def open_url(request,timeout):
        calls.append(clock[0])
        if len(calls)==1:raise HTTPError(request.full_url,429,'rate limited',{'Retry-After':'75'},None)
        return Response()
    monkeypatch.setattr(models,'_NEXT_REQUEST',0.)
    monkeypatch.setattr(models.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(models.time,'sleep',sleep)
    monkeypatch.setattr(models,'urlopen',open_url)
    assert models._get('https://alphafold.ebi.ac.uk/api/prediction/P12345')==b'payload'
    assert calls==[0.,75.] and max(sleeps)<=30
