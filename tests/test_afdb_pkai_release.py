import copy
import hashlib

import numpy as np
import pytest

from afdb_v7_pkai_release import KIND,balanced_shards,verify_annotation


def example():
    owner=dict(unit_id='sabdab:example',source='sabdab',n_res=3,operational_role='validation',
        native_context_sha256='native',view_frame_sha256='frame',view_manifest_sha256='manifest',
        assemblies=[dict(state='A',chains=['H','L'],residues=2),dict(state='B',chains=['G'],residues=1)])
    mappings=dict(A=dict(residues=[['A',1,'H',1,''],['B',2,'L',1,'']],termini=[]),
        B=dict(residues=[['A',1,'G',1,'']],termini=[]))
    labels={m:dict(A=[['H',1,'','ASP',4.],['L',1,'','LYS',10.]],B=[['G',1,'','GLU',4.]]) for m in ['pkai','pkai_plus']}
    labels['errors']=[]
    data=b'prepared teacher atoms\n'
    meta={k:owner[k] for k in ['operational_role','native_context_sha256','view_frame_sha256','view_manifest_sha256']}
    meta.update(parent=owner['unit_id'],annotation_run_sha256='run',annotation_kind=KIND,
        training_qualified=False,training_activated=False,
        result=dict(unit_id=owner['unit_id'],source='sabdab',n_res=3,status='teacher_predictions_obtained',
            training_qualified=False,training_activated=False),
        alternate=dict(labels=labels,request=dict(states=['A','B'],mappings=mappings,teacher_input_pins={'model':'sha'}),
            preparation={s:dict(teacher_pdb_sha256=hashlib.sha256(data).hexdigest()) for s in ['A','B']}))
    record=dict(metadata=meta,arrays={'alternate_teacher_pdb_'+s:np.frombuffer(data,np.uint8) for s in ['A','B']})
    return record,dict(id=owner['unit_id']),owner


def test_verify_grouped_biological_assemblies_and_models():
    record,index,owner=example()
    verify_annotation(record,index,owner,'run',{'model':'sha'})


@pytest.mark.parametrize('mutation',['native','view','role','run','missing_B','split_HL','foreign_site','model_identity','nonfinite','pdb','activation','teacher_pins'])
def test_reject_context_grouping_model_and_payload_changes(mutation):
    record,index,owner=example();meta=record['metadata'];alt=meta['alternate']
    if mutation=='native':meta['native_context_sha256']='wrong'
    if mutation=='view':meta['view_frame_sha256']='wrong'
    if mutation=='role':meta['operational_role']='train'
    if mutation=='run':meta['annotation_run_sha256']='wrong'
    if mutation=='missing_B':del alt['labels']['pkai_plus']['B']
    if mutation=='split_HL':alt['request']['mappings']['A']['residues'].pop()
    if mutation=='foreign_site':alt['labels']['pkai']['A'].append(['G',1,'','GLU',4.])
    if mutation=='model_identity':alt['labels']['pkai_plus']['A'].pop()
    if mutation=='nonfinite':alt['labels']['pkai_plus']['A'][0][4]=float('nan')
    if mutation=='pdb':record['arrays']['alternate_teacher_pdb_A']=np.frombuffer(b'changed',np.uint8)
    if mutation=='activation':meta['result']['training_qualified']=True
    if mutation=='teacher_pins':alt['request']['teacher_input_pins']['model']='changed'
    with pytest.raises(ValueError):verify_annotation(record,index,owner,'run',{'model':'sha'})


def test_withheld_units_need_a_diagnostic_and_cannot_publish_partial_teacher():
    record,index,owner=example();meta=record['metadata']
    meta['result'].update(status='withheld_teacher_failure',error='completion identity check')
    with pytest.raises(ValueError,match='partial teacher'):verify_annotation(record,index,owner,'run')
    del meta['alternate'];record['arrays']={}
    verify_annotation(record,index,owner,'run')
    del meta['result']['error']
    with pytest.raises(ValueError,match='Unexplained'):verify_annotation(record,index,owner,'run')


def test_balanced_shards_preserve_all_owners_and_keep_large_units_spread():
    rows=[dict(unit_id=str(i),n_res=100+i*20) for i in range(103)]
    original=copy.deepcopy(rows);bins=balanced_shards(rows,max_records=25)
    assert len(bins)==5 and max(len(batch) for batch,weight in bins)<=25
    ids=[r['unit_id'] for batch,weight in bins for r in batch]
    assert len(ids)==len(set(ids))==103 and rows==original
    assert all(sum(r['n_res']>=2060 for r in batch)<=1 for batch,weight in bins)
    assert balanced_shards(list(reversed(rows)),max_records=25)==bins
