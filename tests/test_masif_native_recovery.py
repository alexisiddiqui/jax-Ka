from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import pytest
from biotite.structure.info import residue

from masif_native_recovery import complete_from_pqr, validate_completion, pdb_atoms, retry_msms


def test_surface_subprocess_wrapper_preserves_timeout_exception(tmp_path, monkeypatch):
    from masif_paper_bridge import setup_surface
    original = subprocess.Popen
    original_path = list(sys.path)
    try:
        setup_surface(tmp_path)
        with pytest.raises(subprocess.TimeoutExpired):
            subprocess.run([sys.executable, '-c', 'import time; time.sleep(10)'],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=.05)
    finally:
        monkeypatch.setattr(subprocess, 'Popen', original)
        sys.path[:] = original_path


def native_and_pqr():
    template = residue('GLU'); native = []; pqr = []; allowed = [('A', 1, 'GLU', 'CD')]
    serial = 0
    for name, element, xyz in zip(template.atom_name, template.element, template.coord):
        if element in ('H', 'D') or name == 'OXT': continue
        serial += 1; x, y, z = xyz
        pqr.append('ATOM %d %s GLU A 1 %.3f %.3f %.3f 0.0 1.5' % (serial, name, x, y, z))
        if name != 'CD':
            native.append('ATOM  %5d %4s GLU A   1    %8.3f%8.3f%8.3f  1.00  0.00          %2s' % (serial, name, x, y, z, element))
    return '\n'.join(native) + '\nEND\n', '\n'.join(pqr) + '\n', allowed


def test_missing_only_completion_preserves_all_observed_coordinates():
    native, pqr, allowed = native_and_pqr()
    native = native.replace('END\n', 'CONECT    1    2\nEND\n')
    completed, proof = complete_from_pqr(native, pqr, allowed)
    before, _ = pdb_atoms(native); after, _ = pdb_atoms(completed)
    assert after.keys() - before.keys() == {('A', 1, 'GLU', 'CD')}
    assert all(np.array_equal(after[k][0], before[k][0]) for k in before)
    checked = validate_completion(native, completed)
    assert checked['checked_new_heavy_bonds'] == 3
    assert checked['added_heavy_atoms'] == proof['added_heavy_atoms']
    assert 'CONECT    1    2' in completed
    with pytest.raises(ValueError, match='connectivity'):
        validate_completion(native, completed.replace('CONECT    1    2\n', ''))


@pytest.mark.parametrize('defect', ['native-moved', 'native-renamed', 'unregistered-addition'])
def test_parse_completion_rejects_uncontrolled_native_changes(defect):
    native, pqr, allowed = native_and_pqr()
    rows = pqr.splitlines(); fields = rows[0].split()
    if defect == 'native-moved': fields[6] = str(float(fields[6]) + .2)
    elif defect == 'native-renamed': fields[2] = 'XX'
    elif defect == 'unregistered-addition': allowed = []
    rows[0] = ' '.join(fields)
    with pytest.raises(ValueError): complete_from_pqr(native, '\n'.join(rows), allowed)


def test_completion_geometry_checks_do_not_accept_a_misplaced_new_carbon():
    native, pqr, allowed = native_and_pqr()
    completed, _ = complete_from_pqr(native, pqr, allowed)
    rows = completed.splitlines()
    for i, row in enumerate(rows):
        if row.startswith('ATOM') and row[12:16].strip() == 'CD':
            rows[i] = row[:30] + '%8.3f' % 50. + row[38:]
    with pytest.raises(ValueError, match='bond geometry'):
        validate_completion(native, '\n'.join(rows))


def test_msms_retry_only_changes_input_order_and_keeps_probe_and_density(tmp_path, monkeypatch):
    lines = ['0 0 0 1.4 1 A_1_x_GLU_O', '1 0 0 1.7 1 A_1_x_GLU_C']
    called = []
    def run(command, **kwargs):
        source = Path(command[command.index('-if') + 1]); called.append(source.read_text().splitlines())
        assert command[command.index('-probe') + 1] == '1.5'
        assert command[command.index('-density') + 1] == '3.0'
        return SimpleNamespace(returncode=1 if len(called) == 1 else 0, stderr='numerical failure')
    monkeypatch.setattr('masif_native_recovery.subprocess.run', run)
    records = []
    assert retry_msms(lines, 'msms', lambda prefix: ('v','f','n','names'), tmp_path/'mesh', 3, 120, records) == ('v','f','n','names')
    assert called[0] != called[1] and all(Counter(x) == Counter(lines) for x in called)
    assert len({r['atom_sphere_multiset_sha256'] for r in records}) == 1


def test_rigid_msms_retry_preserves_geometry_and_returns_vertices_to_native_frame(tmp_path, monkeypatch):
    original=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    lines=['%g %g %g 1.4 1 atom%d' % (*p,i) for i,p in enumerate(original)]
    called=[];current=[]
    def run(command,**kwargs):
        current[:]=Path(command[command.index('-if')+1]).read_text().splitlines();called.append(list(current))
        return SimpleNamespace(returncode=0 if len(called)==3 else 1,stderr='numerical degeneracy')
    def read(prefix):
        xyz=np.array([[float(x) for x in row.split()[:3]] for row in current])
        return xyz,np.array([[0,1,2]]),np.zeros((3,3)),[row.split()[-1] for row in current]
    monkeypatch.setattr('masif_native_recovery.subprocess.run',run)
    records=[];vertices,_,_,names=retry_msms(lines,'msms',read,tmp_path/'mesh',4,120,records)
    expected=np.array([original[int(name[4:])] for name in names])
    assert np.allclose(vertices,expected,atol=1e-9,rtol=0)
    assert records[-1]['rigid_sampling_transform']['native_roundtrip_max_error_A']<1e-7
    called.clear();records=[]
    def successful(command,**kwargs):
        current[:]=Path(command[command.index('-if')+1]).read_text().splitlines()
        return SimpleNamespace(returncode=0,stderr='')
    monkeypatch.setattr('masif_native_recovery.subprocess.run',successful)
    vertices,_,_,names=retry_msms(lines,'msms',read,tmp_path/'forced',4,120,records,start_attempt=2)
    assert records[0]['attempt']==2 and records[0]['rigid_sampling_transform'] is not None
    assert np.allclose(vertices,np.array([original[int(name[4:])] for name in names]),atol=1e-9,rtol=0)
