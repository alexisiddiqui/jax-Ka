"""Policy and peptide-bond regression checks for the isolated native repair."""
import sys
import numpy as np
from pkabench.sabdab_repair import FIXER_SITE,is_short,_topology


def test_existing_long_gap_v1_boundary():
    for kind,length,expected in [('internal_gap',1,True),('internal_gap',3,True),('internal_gap',4,False),('terminal_gap',10,True),('terminal_gap',11,False),('missing_atoms',1,False)]:
        assert is_short(dict(kind=kind,length=length)) is expected


def test_unresolved_breaks_stay_unbonded_and_filled_gaps_are_bonded():
    import biotite.structure as s
    sys.path.insert(0,str(FIXER_SITE))
    import openmm
    sys.path.remove(str(FIXER_SITE))
    atoms=s.AtomArray(12)
    atoms.chain_id[:]='A';atoms.res_id[:]=np.repeat([1,2,7],4);atoms.res_name[:]='GLY'
    atoms.atom_name[:]=['N','CA','C','O']*3;atoms.element[:]=['N','C','C','O']*3
    atoms.coord[:]=np.asarray([[i*5.,j*.1,0.] for i in range(3) for j in range(4)])
    top,_=_topology(atoms,split=True,force_join={('A',1,2)})
    peptide={(int(a.residue.id),int(b.residue.id)) for a,b in top.bonds() if a.residue!=b.residue and {a.name,b.name}=={'C','N'}}
    assert (1,2) in peptide or (2,1) in peptide
    assert (2,7) not in peptide and (7,2) not in peptide
    assert len(list(top.chains()))==2
