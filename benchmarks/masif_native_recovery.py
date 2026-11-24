"""Checked, missing-only PARSE completion; compatible with container Python 3.6."""
import hashlib
import json
from pathlib import Path
import subprocess
from collections import Counter

import numpy as np

REPAIRED_SURFACE_POLICY = 'terminal-oxt-parse-repair-mesh-coverage-v3'


def validate_completion(native_text, completed_text):
    """Independent CCD, bond and exact observed-coordinate checks on host."""
    from biotite.structure.info import residue
    native, _ = pdb_atoms(native_text); completed, _ = pdb_atoms(completed_text)
    connectivity = lambda text: sorted(line for line in text.splitlines() if line.startswith(('CONECT', 'SSBOND')))
    if connectivity(native_text) != connectivity(completed_text):
        raise ValueError('Completed input changed native connectivity records')
    if not native.keys() <= completed.keys():
        raise ValueError('Completed input lost native atoms')
    for key in native:
        if not np.array_equal(native[key][0], completed[key][0]):
            raise ValueError('Completed input moved a native heavy atom')
    added = completed.keys() - native.keys(); templates = {}; checked_bonds = 0
    for key in added:
        chain, number, name, atom = key
        if name not in templates:
            templates[name] = residue(name)
        template = templates[name]
        names = list(template.atom_name)
        if atom not in names or template.element[names.index(atom)] in ('H', 'D'):
            raise ValueError('Completed input contains a non-CCD heavy atom')
        bonds = template.bonds.as_array()
        index = names.index(atom)
        for left, right, _ in bonds:
            if index not in (left, right): continue
            other = int(right if left == index else left)
            if template.element[other] in ('H', 'D'): continue
            neighbor = (chain, number, name, names[other])
            if neighbor not in completed:
                raise ValueError('Completion left a missing bonded heavy atom')
            distance = float(np.linalg.norm(completed[key][0] - completed[neighbor][0]))
            if not .9 <= distance <= 2.15:
                raise ValueError('Invalid bond geometry at newly completed atom: ' + str(key))
            checked_bonds += 1
        others = [v[0] for k, v in completed.items() if k != key]
        if np.min(np.linalg.norm(np.asarray(others) - completed[key][0], axis=1)) < .8:
            raise ValueError('Newly completed atom has a gross heavy-atom overlap')
    if not added:
        raise ValueError('A completion profile requires actual missing heavy atoms')
    return dict(added_heavy_atoms=[list(k) for k in sorted(added)], checked_new_heavy_bonds=checked_bonds,
        native_heavy_coordinates_preserved=True, native_connectivity_preserved=True)


def completion_frame(reference):
    from pkatrain.augmentation_store import AugmentationStore
    from pkabench.runtime import digest
    path = Path(reference['store'])
    if digest(path / 'manifest.json') != reference['manifest_sha256']:
        raise ValueError('Native completion store changed')
    with AugmentationStore(path) as store:
        if store.by_id[reference['id']]['sha256'] != reference['frame_sha256']:
            raise ValueError('Native completion frame changed')
        return store.raw(reference['id'])


def apply_completion(reference, path):
    frame = completion_frame(reference); arrays = frame['arrays']
    if Path(path).read_bytes() != arrays['native_input_pdb'].tobytes():
        raise ValueError('Completion does not match the actual native export')
    native = arrays['native_input_pdb'].tobytes().decode(); completed = arrays['completed_input_pdb'].tobytes().decode()
    checks = validate_completion(native, completed)
    proof = frame['metadata']['native_completion']
    if checks['added_heavy_atoms'] != proof['added_heavy_atoms']:
        raise ValueError('Completed atom inventory differs from its receipt')
    Path(path).write_text(completed)
    return dict(proof, independent_geometry_checks=checks), arrays


def retry_msms(lines, binary, read_msms, prefix, attempts, timeout, records, start_attempt=0):
    """Retry the same physical spheres; return any rotated mesh to native axes."""
    original = Counter(lines); prefix = Path(prefix); identity = hashlib.sha256('\n'.join(sorted(lines)).encode()).hexdigest()
    if not 0 <= start_attempt < attempts: raise ValueError('Invalid MSMS retry range')
    for attempt in range(start_attempt, attempts):
        order = (list(range(len(lines))) if attempt == 0 else list(reversed(range(len(lines)))) if attempt == 1
            else np.random.RandomState(attempt - 2).permutation(len(lines)).tolist())
        selected = [lines[i] for i in order]
        if Counter(selected) != original: raise ValueError('MSMS retry changed native atom spheres')
        rotation = None; center = None; transform = None
        if attempt >= 2:
            fields = [line.split() for line in selected]
            xyz = np.asarray([[float(x) for x in row[:3]] for row in fields])
            axis = np.asarray([1., 2., 3.] if attempt % 2 == 0 else [-2., 1., .3]); axis /= np.linalg.norm(axis)
            angle = .731 if attempt % 2 == 0 else 1.137
            x, y, z = axis; cross = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
            rotation = np.eye(3)*np.cos(angle)+(1-np.cos(angle))*np.outer(axis,axis)+np.sin(angle)*cross
            center = xyz.mean(axis=0); rotated = (xyz-center) @ rotation.T
            selected = ['%.12f %.12f %.12f %s' % (p[0],p[1],p[2],' '.join(row[3:])) for p,row in zip(rotated,fields)]
            actual = np.asarray([[float(x) for x in row.split()[:3]] for row in selected])
            error = float(np.max(np.abs(actual @ rotation + center - xyz)))
            if error > 1e-7 or not np.allclose(rotation.T @ rotation,np.eye(3),atol=1e-12,rtol=0):
                raise ValueError('MSMS rigid sampling transform changed native geometry')
            if Counter(' '.join(row[3:]) for row in fields)!=Counter(' '.join(line.split()[3:]) for line in selected):
                raise ValueError('MSMS rigid sampling transform changed atom identities/radii')
            transform = dict(rotation=rotation.tolist(),center=center.tolist(),native_roundtrip_max_error_A=error)
        current = Path(str(prefix) + '-%d' % attempt); source = Path(str(current) + '.xyzrn')
        source.write_text('\n'.join(selected) + '\n')
        record = dict(attempt=attempt, atom_sphere_multiset_sha256=identity, timeout_s=timeout,rigid_sampling_transform=transform)
        try:
            process = subprocess.run([str(binary), '-density', '3.0', '-hdensity', '3.0', '-probe', '1.5',
                '-if', str(source), '-of', str(current), '-af', str(current)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=timeout)
            if process.returncode: raise RuntimeError('MSMS retry failed: ' + process.stderr[-1000:])
            value = read_msms(str(current))
            if rotation is not None:
                vertices,faces,normals,names=value
                value=(np.asarray(vertices) @ rotation+center,faces,np.asarray(normals) @ rotation,names)
            record['status'] = 'complete'; records.append(record)
            return value
        except (RuntimeError, subprocess.TimeoutExpired, ValueError, OSError) as error:
            record.update(status='failed', error=str(error)[-1200:]); records.append(record)
    raise RuntimeError('MSMS failed all coordinate-preserving atom-order retries: ' + repr(records)[-3000:])


def pdb_atoms(text):
    atoms = {}; order = []
    for line in text.splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        name = line[12:16].strip()
        if name.startswith(('H', 'D')) or line[76:78].strip() in ('H', 'D'):
            continue
        key = (line[21], int(line[22:26]), line[17:20], name)
        if key in atoms:
            raise ValueError('Duplicate native heavy atom')
        coords = np.array([float(line[k:k+8]) for k in (30, 38, 46)])
        if not np.isfinite(coords).all():
            raise ValueError('Nonfinite native heavy atom')
        atoms[key] = (coords, line); order.append(key)
    if not atoms:
        raise ValueError('Empty native input')
    return atoms, order


def complete_from_pqr(native_text, pqr_text, allowed_missing):
    """Retain every original PDB line/coordinate; insert only CCD-allowed atoms."""
    native, order = pdb_atoms(native_text); pqr = {}
    for line in pqr_text.splitlines():
        if not line.startswith(('ATOM ', 'HETATM ')):
            continue
        fields = line.split()
        if len(fields) != 11:
            raise ValueError('PARSE completion requires explicit chain IDs')
        _, _, name, residue, chain, number, x, y, z, _, _ = fields
        if name.startswith(('H', 'D')):
            continue
        key = (chain, int(number), residue, name)
        coords = np.array([float(x), float(y), float(z)])
        if key in pqr or not np.isfinite(coords).all():
            raise ValueError('Duplicate or nonfinite PARSE heavy atom')
        pqr[key] = coords
    if not native.keys() <= pqr.keys():
        raise ValueError('PARSE completion lost or renamed a native heavy atom')
    change = max(float(np.max(np.abs(pqr[k] - native[k][0]))) for k in native)
    if change > .002:
        raise ValueError('PARSE completion moved observed native coordinates')
    allowed = {tuple(k) for k in allowed_missing}; added = sorted(pqr.keys() - native.keys())
    if not set(added) <= allowed:
        raise ValueError('PARSE completion added an atom outside the native CCD gaps')
    if set(added) != allowed:
        raise ValueError('PARSE completion left native heavy-atom gaps')
    by_residue = {}
    for key in added:
        by_residue.setdefault(key[:3], []).append(key)
    result = []; serial = max(int(value[1][6:11]) for value in native.values())
    for i, key in enumerate(order):
        original = native[key][1]
        result.append(original)
        if i + 1 == len(order) or order[i+1][:3] != key[:3]:
            for new in by_residue.get(key[:3], []):
                serial += 1; chain, number, residue, name = new; x, y, z = pqr[new]
                result.append('ATOM  %5d %4s %3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s' %
                    (serial, name, residue, chain, number, x, y, z, 1., 0., name[0]))
            if i+1 < len(order) and order[i+1][0] != key[0]:
                result.append('TER')
    result.extend(line for line in native_text.splitlines() if line.startswith(('CONECT', 'SSBOND')))
    result.extend(['TER', 'END']); completed = '\n'.join(result) + '\n'
    check, _ = pdb_atoms(completed)
    if any(not np.array_equal(check[k][0], native[k][0]) for k in native):
        raise ValueError('Completion did not preserve native coordinates exactly')
    return completed, dict(policy=REPAIRED_SURFACE_POLICY, original_heavy_atoms=len(native),
        added_heavy_atoms=[list(k) for k in added], native_heavy_coordinates_preserved=True,
        native_connectivity_preserved=True,
        max_pqr_native_coordinate_change_A=change,
        native_input_sha256=hashlib.sha256(native_text.encode()).hexdigest(),
        completed_input_sha256=hashlib.sha256(completed.encode()).hexdigest(),
        pqr_sha256=hashlib.sha256(pqr_text.encode()).hexdigest(),
        pdb2pqr_repair_limit_unchanged=True)


def repair_native(input_path, output_path, allowed_missing, *, timeout=600):
    input_path = Path(input_path); output_path = Path(output_path)
    pqr = output_path.with_suffix('.pqr')
    command = ['/root/pdb2pqr/pdb2pqr.py', '--ff=parse', '--whitespace', '--noopt', '--chain',
        '--apbs-input', str(input_path), str(pqr)]
    process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        universal_newlines=True, timeout=timeout)
    if process.returncode:
        raise RuntimeError('PARSE native completion rejected input: ' + process.stdout[-2500:] + process.stderr[-1000:])
    completed, proof = complete_from_pqr(input_path.read_text(), pqr.read_text(), allowed_missing)
    output_path.write_text(completed); proof['command'] = command
    return proof


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(__doc__); parser.add_argument('--jobs', type=Path, required=True)
    args = parser.parse_args()
    for job in json.loads(args.jobs.read_text()):
        try:
            proof = repair_native(job['input'], job['output'], job['allowed_missing'])
            result = dict(status='complete', proof=proof)
        except Exception as error:
            result = dict(status='failed', error=type(error).__name__ + ': ' + str(error))
        Path(job['receipt']).write_text(json.dumps(result, indent=2) + '\n')
