import copy
from types import SimpleNamespace

import numpy as np
import pytest

from pkatrain import afdb_repaired as repaired
from afdb_v7_repair_refresh import assert_same_owners,query_identity,merge_candidates
from afdb_v7_pkai_pilot import real_termini


def test_unmodified_source_reuse_requires_same_owner_role_scope_and_weight():
    a=[dict(unit_id='pinder:x',source='pinder',operational_role='train',n_res=20,min_fraction=.2)]
    assert_same_owners(a,copy.deepcopy(a),'pinder')
    for key,value in [('operational_role','validation'),('n_res',21),('min_fraction',.3)]:
        b=copy.deepcopy(a);b[0][key]=value
        with pytest.raises(ValueError,match='sampling changed'):assert_same_owners(a,b,'pinder')


def test_native_fallback_joins_exact_prepared_coordinates_without_repairing(monkeypatch):
    uid='sabdab:x';arrays={'canonical_cif':np.frombuffer(b'exact original coordinates',np.uint8),'side':np.array([0,1])}
    prepared=dict(metadata=dict(structure=dict(native_coordinate_sha256='native'),
        result=dict(true_termini=[dict(chain='H',number=1,insertion='',group='NTERM')],known_termini=[])),arrays=arrays)
    teacher=dict(metadata=dict(labels={'pkai':'existing'},true_termini=[dict(chain='H',number=1,insertion='',group='NTERM')]),arrays={'teacher_pdb_A':np.frombuffer(b'A',np.uint8)})
    selected=SimpleNamespace(by_id={uid:dict(sha256='teacher',summary=dict(repair_tier='native'))},raw=lambda key:teacher)
    original=SimpleNamespace(by_id={uid:dict(sha256='prepared')},raw=lambda key:prepared)
    monkeypatch.setattr(repaired,'frames',lambda path:selected if path=='selected' else original)
    row=dict(unit_id=uid,native_repair=dict(store='selected',frame_sha256='teacher',tier='native',
        native_prepared_store='original',native_prepared_frame_sha256='prepared'))
    frame=repaired.repaired_frame(row)
    assert frame['arrays']['canonical_cif'] is arrays['canonical_cif']
    assert frame['metadata']['labels']==teacher['metadata']['labels']
    assert frame['metadata']['structure']['native_coordinate_sha256']=='native'
    row['native_repair']['frame_sha256']='stale'
    with pytest.raises(ValueError,match='tier changed'):repaired.repaired_frame(row)


def test_repaired_teacher_uses_repaired_true_termini_not_legacy_prepared_store():
    native=dict(true_termini=[dict(chain='G',number=185,insertion='',group='CTERM')])
    assert real_termini(dict(source='sabdab',native_adapter='sabdab-repair-v2'),native)=={('G',185,'','CTERM')}


def test_repaired_query_identity_catches_source_position_changes_with_same_shape():
    fields=['query_residue','query_group','query_site','site_residue','site_type']
    graph={k:np.arange(4,dtype=np.int32) for k in fields};reference=query_identity(graph)
    changed=copy.deepcopy(graph);changed['query_residue'][2]=3
    assert query_identity(changed)!=reference


def test_accession_refresh_preserves_pdbe_candidates_from_previous_census():
    chain=dict(chain='G',side='B',author_chains=['A'],candidates=[],accession_mapping_status='local_cif_empty')
    previous=dict(chain='G',side='B',author_chains=['A'],candidates=[dict(accession='OLD_PDBe')])
    merge_candidates(chain,previous,dict(status='mapped',authors={'A':['NEW_PDBe'],'H':['OTHER_CHAIN']}),{'OLD_PDBe':'available'})
    assert [r['accession'] for r in chain['candidates']]==['NEW_PDBe','OLD_PDBe']
    assert chain['candidates'][1]['availability']=='available'
    wrong=dict(previous,side='A')
    with pytest.raises(ValueError,match='another biological chain'):merge_candidates(chain,wrong,{}, {})
