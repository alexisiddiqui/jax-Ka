"""Frozen cropped-Fv PINDER inputs for joint antibody/antigen surface export."""
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np

from .runtime import digest


PREPARED_FORMAT = 'pinder-native-fv-v1'
INVENTORY_FORMAT = 'pinder-native-fv-surface-inventory-v1'
FV_SCOPE = 'v6c-native-observed-Fv-coordinates'


def native_atom_sha256(atoms):
    """Same atom/context contract as the exhaustive v7 native-scope audit."""
    value = hashlib.sha256()
    for field in ['chain_id', 'res_id', 'ins_code', 'res_name', 'atom_name', 'element']:
        value.update(json.dumps(getattr(atoms, field).tolist(), separators=(',', ':')).encode())
    value.update(np.asarray(atoms.coord, np.float32).tobytes())
    return value.hexdigest()


def prepared_reference(native, member):
    """Use the audited actual Fv CIF and original crop/biological-side evidence."""
    if (native['status'] != 'checked' or native['source'] != 'pinder' or
            native['input_scope_id'] != FV_SCOPE or native['unit_id'] != member['unit_id']):
        raise ValueError('Reference requires an audited current PINDER Fv input')
    if member['operational_role'] not in ('train', 'validation'):
        raise ValueError('Fv surface is outside operational membership')
    pins = native['input_pins']
    cifs = [p for p in pins if Path(p['path']).name == 'AB.cif.gz']
    evidence = [p for p in pins if Path(p['path']).name == 'structure.json']
    if len(cifs) != 1 or len(evidence) != 1:
        raise ValueError('Fv context requires one pinned CIF and crop/side evidence')
    sides = {r['chain']: r['side'] for r in native['side_by_chain']}
    if sides.get('H') != 'A' or sides.get('G') != 'B' or not set(sides) <= {'H', 'L', 'G'} or sides.get('L', 'A') != 'A':
        raise ValueError('Fv context must retain supplied H/L versus G biological sides')
    return dict(prepared_format=PREPARED_FORMAT, source='pinder', unit_id=native['unit_id'],
        cid=native['source_native_id'], n=native['n_res'], input_scope_id=FV_SCOPE,
        native_coordinate_sha256=native['prepared_student_context_sha256'],
        cif_path=cifs[0]['path'], cif_sha256=cifs[0]['sha256'],
        structure_path=evidence[0]['path'], structure_sha256=evidence[0]['sha256'],
        side_by_chain=sides, native_source_split=member['native_source_split'],
        operational_role=member['operational_role'], operational_group=member['group'])


def load_prepared(reference):
    from biotite.structure.io import pdbx
    from jaxpropka.topology import load_topology
    if (reference['prepared_format'] != PREPARED_FORMAT or reference['source'] != 'pinder' or
            reference['input_scope_id'] != FV_SCOPE or reference['unit_id'] != 'pinder:' + reference['cid']):
        raise ValueError('Invalid prepared Fv source identity/scope')
    for field in ['cif', 'structure']:
        if digest(reference[field + '_path']) != reference[field + '_sha256']:
            raise ValueError('Pinned Fv input changed: ' + field)
    evidence = json.loads(Path(reference['structure_path']).read_text())
    if evidence['cif_sha256'] != reference['cif_sha256']:
        raise ValueError('Fv crop evidence refers to different coordinates')
    with gzip.open(reference['cif_path'], 'rt') as stream:
        atoms = pdbx.get_structure(pdbx.CIFFile.read(stream), model=1, altloc='occupancy',
            use_author_fields=True, include_bonds=True)
    topology = load_topology(atoms, gap_policy='cap', freeze_disulfides=True)
    if topology.n_residues != reference['n'] or native_atom_sha256(topology.atoms) != reference['native_coordinate_sha256']:
        raise ValueError('Fv native atom inventory/coordinates differ from the model input')
    chains = {key.chain for key in topology.keys}
    expected = {c:'A' if c in {'H', 'L'} else 'B' for c in chains}
    if not {'H', 'G'} <= chains or not chains <= {'H', 'L', 'G'} or reference['side_by_chain'] != expected:
        raise ValueError('Fv H/L versus G partner partition differs')
    sides = [0 if reference['side_by_chain'][key.chain] == 'A' else 1 for key in topology.keys]
    if sides != evidence['side_by_residue']:
        raise ValueError('Fv side map differs from original crop evidence')
    return topology, reference


def surface_inventory(path):
    path = Path(path); data = json.loads(path.read_text())
    if data.get('format') != INVENTORY_FORMAT:
        raise ValueError('Unknown PINDER Fv surface inventory')
    for source, expected in data['source_pins'].items():
        if digest(source) != expected:
            raise ValueError('Fv source inventory changed: ' + source)
    units = data['surface_units']; seen = set(); pairs = {}
    for item in units:
        ref = item['prepared_native']; state = item['state']; ids = item['canonical_residue_ids']
        if (item['dataset'] != 'pinder' or state not in ('A', 'B') or item['id'] in seen or
                item['id'] != 'pinder/' + item['cid'] + '/' + state or ref['cid'] != item['cid']):
            raise ValueError('Invalid or duplicate Fv surface identity')
        split = {'train':'train', 'validation':'val'}[ref['operational_role']]
        if item['split'] != split or item['group'] != ref['operational_group']:
            raise ValueError('Fv operational membership differs from its reference')
        if not ids or ids != sorted(set(ids)) or len(ids) != item['n'] or min(ids) < 0 or max(ids) >= ref['n']:
            raise ValueError('Invalid Fv canonical residue selection')
        if item['role'] != ('Ab' if state == 'A' else 'Ag'):
            raise ValueError('Fv biological role differs')
        pairs.setdefault(item['cid'], {})[state] = item
        seen.add(item['id'])
    for pair in pairs.values():
        if set(pair) != {'A', 'B'} or pair['A']['prepared_native'] != pair['B']['prepared_native']:
            raise ValueError('Incomplete or inconsistent Fv partner pair')
        a, b = (pair[s]['canonical_residue_ids'] for s in ['A', 'B'])
        if set(a) & set(b) or sorted(a + b) != list(range(pair['A']['prepared_native']['n'])):
            raise ValueError('Fv surfaces do not partition the model input')
    return units, dict(inventory_sha256=digest(path), unit_policy=PREPARED_FORMAT,
        source='Pinned v7 PINDER native Fv model inputs; joint H/L versus G', source_inventory=str(path))
