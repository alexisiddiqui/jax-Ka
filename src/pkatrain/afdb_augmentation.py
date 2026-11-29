"""AFDB-derived native-scope views; predictions are never experimental apo.

Native identities, biological groups and supervision are immutable inputs.
This module builds geometry only and never creates teacher labels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json

import numpy as np

KIND = 'afdb-predicted-native-scope-v1'
SOURCE_CODES = {'native': 0, 'af_identical': 1, 'af_backbone_native_type': 2}


@dataclass(frozen=True)
class MappingPolicy:
    identity_min: float = .95
    coverage_min: float = .90
    # A prediction must identify the actual antibody, not a similar Ig segment.
    antibody_exact_sequence: bool = True
    fill_policy: str = 'legacy'
    max_peptide_A: float = 2.2
    min_ca_nonbonded_A: float = 2.5
    sasa_points: int = 100

    def __post_init__(self):
        if self.fill_policy not in {'legacy', 'reject'}:
            raise ValueError('Unknown native-fill policy')
        if not 0 <= self.identity_min <= 1 or not 0 <= self.coverage_min <= 1:
            raise ValueError('Invalid alignment thresholds')

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def parse_model(data):
    """Return one AF model's residue sequence, atoms and pLDDT in file order."""
    import biotite.structure as struc
    from biotite.structure.io import pdbx
    from jaxpropka.parameters import THREE_TO_INDEX, ALPHABET
    atoms = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(data.decode())), model=1,
        altloc='occupancy', use_author_fields=True, extra_fields=['b_factor'])
    atoms = atoms[~np.isin(np.char.upper(atoms.element), ['H', 'D'])]
    if len(set(atoms.chain_id)) != 1:
        raise ValueError('AFDB monomer donor contains multiple chains')
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    residues, sequence, confidence = [], [], []
    for s, e in zip(starts[:-1], starts[1:]):
        residue = atoms[s:e]
        if str(residue.res_name[0]) not in THREE_TO_INDEX:
            raise ValueError('Unsupported AF residue chemistry')
        names = {str(a.atom_name): np.array(a.coord) for a in residue}
        if not {'N', 'CA', 'C', 'O'} <= names.keys():
            raise ValueError('Incomplete AF backbone')
        residues.append(names)
        sequence.append(ALPHABET[THREE_TO_INDEX[str(residue.res_name[0])]])
        confidence.append(float(residue.b_factor[np.flatnonzero(residue.atom_name == 'CA')[0]]))
    if not residues or not np.isfinite(confidence).all():
        raise ValueError('Invalid AF confidence')
    return ''.join(sequence), residues, np.asarray(confidence, np.float32)


def alignment(native, predicted):
    from biotite.sequence import ProteinSequence
    from biotite.sequence.align import SubstitutionMatrix, align_optimal
    result = align_optimal(ProteinSequence(native), ProteinSequence(predicted),
        SubstitutionMatrix.std_protein_matrix(), gap_penalty=(-10, -1),
        terminal_penalty=False, max_number=1)[0]
    trace = np.asarray(result.trace)
    pairs = trace[(trace[:, 0] >= 0) & (trace[:, 1] >= 0)]
    if not len(pairs):
        return pairs, 0., 0.
    identity = np.mean([native[i] == predicted[j] for i, j in pairs])
    return pairs, float(identity), len(pairs) / len(native)


def fit_chain(native_sequence, native_residues, donor, *, antibody=False, policy=None):
    """Fit one donor; return exact native-scope atoms plus explicit provenance."""
    policy = policy or MappingPolicy()
    sequence, residues, confidence = donor
    pairs, identity, coverage = alignment(native_sequence, sequence)
    report = dict(identity=identity, coverage=coverage, aligned=len(pairs),
        filled=len(native_sequence) - len(pairs), mismatches=0, accepted=False)
    if identity < policy.identity_min or coverage < policy.coverage_min:
        return None, report | {'reason': 'alignment_gate'}
    if antibody and policy.antibody_exact_sequence and (identity != 1. or coverage != 1.):
        return None, report | {'reason': 'antibody_identity_or_scope'}
    if report['filled'] and policy.fill_policy == 'reject':
        return None, report | {'reason': 'native_fill_forbidden'}
    if len(pairs) < 3:
        return None, report | {'reason': 'too_few_fit_atoms'}
    moving = np.asarray([residues[j]['CA'] for i, j in pairs], np.float64)
    target = np.asarray([native_residues[i]['CA'] for i, j in pairs], np.float64)
    center, reference = moving.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((moving - center).T @ (target - reference))
    correction = np.eye(3); correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    rmsd = float(np.sqrt(np.mean(np.sum(((moving - center) @ rotation + reference - target) ** 2, axis=1))))
    output = [{k: np.array(v) for k, v in r.items()} for r in native_residues]
    source = np.zeros(len(output), np.int8)
    # Native-filled residues have unknown predicted confidence, never pLDDT100.
    plddt = np.full(len(output), -1., np.float32)
    for i, j in pairs:
        same = native_sequence[i] == sequence[j]
        output[i] = {k: ((v - center) @ rotation + reference).astype(np.float32)
                     for k, v in residues[j].items() if (same or k in {'N', 'CA', 'C', 'O', 'CB'})
                     and not (k == 'CB' and native_sequence[i] == 'G')}
        source[i] = SOURCE_CODES['af_identical' if same else 'af_backbone_native_type']
        plddt[i] = confidence[j]
        report['mismatches'] += int(not same)
    report.update(reason='ok', accepted=True, ca_rmsd_A=rmsd,
        mapping_pairs=pairs.tolist(),
        native_sequence_sha256=hashlib.sha256(native_sequence.encode()).hexdigest(),
        donor_sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
        mean_plddt=float(confidence[pairs[:, 1]].mean()),
        fraction_plddt_lt70=float(np.mean(confidence[pairs[:, 1]] < 70)),
        transform=dict(center=center.tolist(), rotation=rotation.tolist(), reference=reference.tolist()))
    return (output, source, plddt), report


def qualify_geometry(native_backbone, backbone, chain, *, policy=None, groups=None):
    """Cheap geometry checks, independent of RMSD or surface preservation."""
    from scipy.spatial import cKDTree
    policy = policy or MappingPolicy()
    if not np.isfinite(backbone).all():
        return dict(accepted=False, reason='nonfinite_coordinates')
    adjacent = (np.asarray(chain)[1:] == np.asarray(chain)[:-1])
    native_bonds = np.linalg.norm(native_backbone[:-1, 2] - native_backbone[1:, 0], axis=1)
    current_bonds = np.linalg.norm(backbone[:-1, 2] - backbone[1:, 0], axis=1)
    seams = adjacent & (native_bonds < 1.9) & ((current_bonds > policy.max_peptide_A) | (current_bonds < .8))
    pairs = cKDTree(backbone[:, 1]).query_pairs(policy.min_ca_nonbonded_A, output_type='ndarray')
    groups = np.zeros(len(chain),np.int8) if groups is None else np.asarray(groups)
    count = 0 if not len(pairs) else int(np.sum(((pairs[:, 1] - pairs[:, 0] != 1) | (np.asarray(chain)[pairs[:, 0]] != np.asarray(chain)[pairs[:, 1]])) & (groups[pairs[:,0]]==groups[pairs[:,1]])))
    return dict(accepted=not np.any(seams) and count == 0, reason='ok' if not np.any(seams) and count == 0 else 'invalid_geometry',
        peptide_seams=int(seams.sum()), ca_nonbonded_clashes=count)


def choose_sides(fits, chains, *, paired, atomic_assembly=False):
    """Keep a whole native Fv if any of its required chains failed."""
    selected = [fit is not None for fit in fits]
    if atomic_assembly and not all(selected):selected=[False]*len(selected)
    antibody = [i for i, c in enumerate(chains) if c['chain_class'] == 'antibody']
    if antibody and not all(selected[i] for i in antibody):
        for i in antibody:
            selected[i] = False
    if not paired:
        return selected, [int(any(selected))], 'assembly_predicted_mixture'
    sides = [int(any(ok for ok, c in zip(selected, chains) if c['side'] == side)) for side in ['A', 'B']]
    composition = ('A_af' if sides[0] else 'A_native') + '+' + ('B_af' if sides[1] else 'B_native')
    return selected, sides, composition


def residue_rsa(residues, names, groups, points=100):
    import biotite.structure as struc
    from .production_residue import MAX_ASA
    xyz, residue_id, atom_names, residue_names, atom_groups = [], [], [], [], []
    for i, (atoms, name, group) in enumerate(zip(residues, names, groups)):
        for atom, coord in atoms.items():
            xyz.append(coord); residue_id.append(i); atom_names.append(atom); residue_names.append(name); atom_groups.append(group)
    array = struc.AtomArray(len(xyz)); array.coord = np.asarray(xyz, np.float32)
    array.res_id = np.asarray(residue_id) + 1; array.res_name = np.asarray(residue_names)
    array.atom_name = np.asarray(atom_names); array.element = np.asarray([a[0] for a in atom_names])
    array.chain_id = np.asarray([str(g) for g in atom_groups]); array.hetero[:] = False
    totals = np.zeros(len(residues), np.float64); atom_groups = np.asarray(atom_groups)
    for group in dict.fromkeys(groups):
        mask = atom_groups == group
        areas = struc.sasa(array[mask], vdw_radii='ProtOr', point_number=points)
        np.add.at(totals, np.asarray(residue_id)[mask], np.nan_to_num(areas))
    return (totals / np.asarray([MAX_ASA[n] for n in names])).astype(np.float32)


def assemble(native_graph, native_backbone, chain_index, residues, names, chains, fits, *, paired, policy=None,atomic_assembly=False):
    """One immutable native identity, one composed view; never modify labels."""
    from pkanet.graph import geometry
    from .site_graph_data import build_site_graph
    from .production_inputs import _sequence_index
    policy = policy or MappingPolicy()
    selected, side_ok, composition = choose_sides(fits, chains, paired=paired,atomic_assembly=atomic_assembly)
    if not any(selected):
        return None, dict(reason='no_qualified_prediction', side_ok=side_ok, composition=composition)
    output = list(residues); source = np.zeros(len(residues), np.int8); confidence = np.full(len(residues), -1., np.float32)
    side = np.empty(len(residues), np.int8)
    offset = 0
    for c, fit, use in zip(chains, fits, selected):
        end = offset + c['residues']
        side[offset:end] = 0 if c['side'] in {'A', 'assembly'} else 1
        if use:
            output[offset:end], source[offset:end], confidence[offset:end] = fit
        offset = end
    if offset != len(residues):
        raise ValueError('Chain scope does not cover native nodes')
    backbone = np.asarray([[a[k] for k in ['N', 'CA', 'C', 'O']] for a in output], np.float32)
    groups = side if paired else np.zeros(len(side),np.int8)
    quality = qualify_geometry(native_backbone, backbone, chain_index, policy=policy,groups=groups)
    # Only contacts inside a biological assembly matter for a free view.
    # Cross-Ab/Ag contacts disappear when those two sides are separated.
    from scipy.spatial import cKDTree
    xyz=[]; atom_residue=[]
    for i,atoms in enumerate(output):
        xyz.extend(atoms.values());atom_residue.extend([i]*len(atoms))
    atom_residue=np.asarray(atom_residue)
    close=cKDTree(np.asarray(xyz)).query_pairs(1.,output_type='ndarray')
    heavy_clashes=0
    if len(close):
        a,b=atom_residue[close[:,0]],atom_residue[close[:,1]]
        exclude=(a==b)|((np.abs(a-b)==1)&(chain_index[a]==chain_index[b]))
        heavy_clashes=int(np.sum(~exclude&(groups[a]==groups[b])))
    quality['heavy_nonbonded_clashes_lt1A']=heavy_clashes
    if heavy_clashes:quality.update(accepted=False,reason='invalid_geometry')
    if not quality['accepted']:
        return None, dict(reason='invalid_geometry', geometry=quality, side_ok=side_ok, composition=composition)
    # Separate biological partners as groups; never split H/L or antigen chains.
    graph_bb = backbone.copy()
    if paired:
        graph_bb[side == 1] += np.array([1000., 0., 0.], np.float32)
    graph, valid = geometry(graph_bb, chain_index)
    nodes = np.array(native_graph['nodes'], np.float32); nodes[:, 23] = valid
    graph.update(nodes=nodes, node_mask=np.array(native_graph['node_mask']),
        query_residue=np.array(native_graph['query_residue']), query_group=np.array(native_graph['query_group']))
    token = np.asarray(native_graph['query_site']) >= 0
    site = build_site_graph(graph_bb, chain_index, nodes, graph['query_residue'][token], graph['query_group'][token])
    query_site = np.full(len(token), -1, np.int32); query_site[token] = site['query_site']; site['query_site'] = query_site
    for key in ['site_residue', 'site_type', 'query_site']:
        if not np.array_equal(site[key], native_graph[key]):
            raise ValueError('Alternate changed native site identity: ' + key)
    graph.update(site)
    graph['backbone'] = np.concatenate((graph_bb.reshape(len(backbone), 12), chain_index[:, None], _sequence_index(chain_index)[:, None]), axis=1).astype(np.float32)
    rsa = residue_rsa(output, names, side.tolist() if paired else [0] * len(side), policy.sasa_points)
    graph.update(rsa_free_alt=rsa,
        alt_ok=np.asarray(side_ok, np.int8), residue_source=source, plddt=confidence,
        surface_ok=(confidence >= 70) & (rsa >= .1), biological_side=side)
    return graph, dict(reason='built', composition=composition, side_ok=side_ok, geometry=quality,
        selected_chains=selected, source_code_schema=SOURCE_CODES, view_kind=KIND,
        policy_sha256=policy.sha256, sidechain_ready=False, coordinates_are_predictions=True)
