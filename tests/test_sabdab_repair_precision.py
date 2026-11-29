"""Coordinate round-trip fallback preserves identity and never bypasses QC."""
import numpy as np
import pytest
import biotite.structure as struc
import pkabench.sabdab_repair as core
from sabdab_v7_repair_precision import repair


def setup(monkeypatch,offset=0.,name='GLY',physical_failure=False):
    atoms=struc.AtomArray(1);atoms.chain_id[:]='A';atoms.res_id[:]=1;atoms.res_name[:]='GLY';atoms.atom_name[:]='CA';atoms.element[:]='C';atoms.coord[:]=[300.,1.,1.]
    fixed=atoms.copy();fixed.coord[0,0]+=offset;fixed.res_name[:]=name;calls=[]
    def convert(top,pos):return fixed.copy()
    def base(a,md,seed=17):
        calls.append(1);out=core._as_atoms(None,None)
        if str(out.res_name[0])!=str(a.res_name[0]) or not np.allclose(out.coord,a.coord,atol=.00002,rtol=0):raise ValueError('PDBFixer changed observed identity/coordinate')
        if physical_failure:raise core.RepairFailure('bad peptide geometry',dict(observed_heavy_rmsd_A=0.))
        return out,dict(observed_heavy_rmsd_A=0.),[]
    monkeypatch.setattr(core,'_as_atoms',convert);monkeypatch.setattr(core,'repair',base)
    return atoms,calls,convert


def test_input_roundtrip_restored_exactly(monkeypatch):
    atoms,calls,convert=setup(monkeypatch,.000030517578125)
    out,qc,_=repair(atoms,{})
    assert len(calls)==2 and np.array_equal(out.coord,atoms.coord)
    assert qc['input_precision_roundtrip_restored_A']<=.0001
    assert core._as_atoms is convert


def test_existing_success_has_identical_path(monkeypatch):
    atoms,calls,convert=setup(monkeypatch)
    out,qc,_=repair(atoms,{})
    assert len(calls)==1 and 'input_precision_roundtrip_restored_A' not in qc
    assert core._as_atoms is convert


def test_substitution_never_retried(monkeypatch):
    atoms,calls,convert=setup(monkeypatch,name='ALA')
    with pytest.raises(ValueError,match='identity'):repair(atoms,{})
    assert len(calls)==1 and core._as_atoms is convert


def test_real_displacement_never_retried(monkeypatch):
    atoms,calls,convert=setup(monkeypatch,.001)
    with pytest.raises(ValueError,match='coordinate'):repair(atoms,{})
    assert len(calls)==1 and core._as_atoms is convert


def test_physical_qc_never_bypassed(monkeypatch):
    atoms,calls,convert=setup(monkeypatch,physical_failure=True)
    with pytest.raises(core.RepairFailure,match='peptide'):repair(atoms,{})
    assert len(calls)==1 and core._as_atoms is convert
