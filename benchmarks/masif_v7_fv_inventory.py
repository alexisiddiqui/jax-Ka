"""Freeze required PINDER Fv surface views from the current v7 native pool."""
import argparse
from pathlib import Path

import pyarrow.parquet as pq

from pkabench.runtime import require_compute, digest, atomic_json
from pkabench.pinder_native_units import FV_SCOPE, INVENTORY_FORMAT, prepared_reference, surface_inventory


def run(args):
    require_compute(threads=2)
    if args.output.exists():
        raise FileExistsError(args.output)
    members = {r['unit_id']:r for r in pq.read_table(args.members).to_pylist() if r['source']=='pinder'}
    native = {r['unit_id']:r for r in pq.read_table(args.native).to_pylist()
        if r['unit_id'] in members and r['input_scope_id']==FV_SCOPE}
    tasks = [r for r in pq.read_table(args.missing).to_pylist() if r['unit_id'] in native]
    contexts = {}; units = []
    for task in tasks:
        uid = task['unit_id']; member = members[uid]; row = native[uid]
        reference = contexts.setdefault(uid, prepared_reference(row, member))
        state = task['state']
        if state not in ('A','B'):
            raise ValueError('Required Fv inventory must contain only A/B')
        units.append(dict(id='pinder/'+member['id']+'/'+state, dataset='pinder', cid=member['id'],
            state=state, role='Ab' if state=='A' else 'Ag', split='train' if member['operational_role']=='train' else 'val',
            group=member['group'], family='pinder_fv_Ab' if state=='A' else 'pinder_fv_Ag',
            n=task['n_res'], canonical_residue_ids=task['canonical_residue_ids'], prepared_native=reference,
            input_scope_id=FV_SCOPE, native_source_split=member['native_source_split'],
            unit_policy='pinder-native-fv-v1', source='current native cropped Fv coordinates; no reconstruction'))
    if not units:
        raise ValueError('No current missing native Fv surfaces')
    atomic_json(args.output, dict(format=INVENTORY_FORMAT, surface_units=units,
        source_pins={str(p):digest(p) for p in [args.members,args.native,args.missing]},
        release_active=False, membership_modified=False))
    surface_inventory(args.output)
    print('Frozen Fv assemblies:',len(contexts),'surfaces:',len(units),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['members','native','missing','output']:
        p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
