"""Verify duplicate representatives after explicit original class-C holds."""
import json
import pyarrow.parquet as pq
from pkabench.runtime import require_compute,atomic_json,digest
from pkatrain.augmentation_store import AugmentationStore
from sabdab_v7_repair_build import ROOT,AUDIT,read
from sabdab_v7_ownership import select_representatives

def run():
    require_compute(threads=2)
    holds={r['unit_id'] for r in read(AUDIT/'scope-holds.json')['records']}|{r['unit_id'] for r in read(ROOT/'class-C-holds.json')['records']}
    with AugmentationStore(ROOT/'build-packed') as store:
        qualified={r['id'] for r in store.rows if r['summary']['status']=='qualified'}-holds
    proofs=pq.read_table(ROOT/'duplicate-pair-checks.parquet').to_pylist()
    expected=select_representatives(qualified,[r for r in proofs if r['unit_id'] in qualified and r['peer'] in qualified])
    included={u for u,r in expected.items() if r['membership_action']=='include_native'}
    rows=pq.read_table(ROOT/'pool-v7-repair-v1/membership.parquet').to_pylist()
    actual={r['unit_id'] for r in rows if r['source']=='sabdab'}
    result=dict(status='passed' if actual==included else 'failed',qualified_after_holds=len(qualified),
        expected_representatives=len(included),actual_representatives=len(actual),missing=sorted(included-actual),
        extra=sorted(actual-included),holds=len(holds),policy='same complete-link lexicographic selection after all eligibility holds',
        pool_sha256=digest(ROOT/'pool-v7-repair-v1/membership.parquet'),release_active=False)
    atomic_json(ROOT/'membership-verification.json',result)
    if actual!=included:raise ValueError(json.dumps(result))

if __name__=='__main__':run()
