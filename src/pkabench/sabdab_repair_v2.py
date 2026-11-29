"""Restricted, sequence-authoritative native SAbDab repair; never model long gaps.

All compute entry points enforce Slurm CPU and 2 GiB/CPU.  PDBFixer supplies
heavy atoms only. Amber14 vacuum relaxation uses hydrogens solely for energy;
no hydrogens or artificial cap oxygens enter teacher/feature coordinates.
"""
from __future__ import annotations
import copy
import io
import json
import os
from pathlib import Path
import random
import sys
import numpy as np

H=Path.home()
FIXER_SITE=H/'_runtime/envs/ibuilder-andd-v1/lib/python3.11/site-packages'
class RepairFailure(ValueError):
    def __init__(self,message,qc):
        super().__init__(message);self.qc=qc


RESTRAINT_K=1_000_000.0  # kJ mol^-1 nm^-2; preserves deposited heavy coordinates


def is_short(d):
    return d['kind'] in ('internal_gap','terminal_gap') and 0<int(d['length'])<=(3 if d['kind']=='internal_gap' else 10)


def atomkey(a):
    return (str(a.chain_id),int(a.res_id),str(a.ins_code).strip(),str(a.atom_name))


def load_frame(frame):
    from biotite.structure.io import pdbx
    f=pdbx.CIFFile.read(io.StringIO(frame['arrays']['canonical_cif'].tobytes().decode()))
    a=pdbx.get_structure(f,model=1,altloc='occupancy',use_author_fields=True,include_bonds=True)
    return a,copy.deepcopy(frame['metadata'])


def cif_bytes(atoms):
    from biotite.structure.io import pdbx
    f=pdbx.CIFFile();pdbx.set_structure(f,atoms);s=io.StringIO();f.write(s);return s.getvalue().encode()


def positions_numbering(atoms,md):
    """Use deposited sequence positions as canonical repaired IDs, preserving origin."""
    out=atoms.copy();lookup={}
    for r in md['structure']['residue_map']:
        old=(r['chain'],r['number'],r['insertion']);lookup[old]=int(r['source_label_position'])
    for i,a in enumerate(atoms):out.res_id[i]=lookup[atomkey(a)[:3]];out.ins_code[i]=''
    return out,lookup


def clashes(atoms):
    """Heavy pairs <2 A outside a residue, excluding peptide C-N and disulfide S-S.

    Also report <1.2 A separately. These are geometry diagnostics, not energy.
    """
    from scipy.spatial import cKDTree
    pairs=cKDTree(atoms.coord).query_pairs(2.,output_type='ndarray');n=severe=0
    for i,j in pairs:
        a,b=atoms[int(i)],atoms[int(j)];ka,kb=atomkey(a)[:3],atomkey(b)[:3]
        if ka==kb:continue
        names={str(a.atom_name),str(b.atom_name)}
        if ka[0]==kb[0] and abs(ka[1]-kb[1])==1 and names=={'C','N'}:continue
        d=float(np.linalg.norm(a.coord-b.coord))
        if names=={'SG'} and d<2.3:continue
        n+=1;severe+=d<1.2
    return dict(heavy_lt2_A=n,heavy_lt1p2_A=severe)


def _topology(atoms, *, split=False, force_join=()):
    """OpenMM topology from exact heavy atoms; split all unresolved peptide breaks."""
    from openmm import app, unit
    top=app.Topology();pos=[];previous=None;res=None;chain=None;ca={}
    for a in atoms:
        key=atomkey(a)[:3]
        if key!=previous:
            broken=previous is None or key[0]!=previous[0]
            if not broken and split:
                n=atoms.coord[(atoms.chain_id==key[0])&(atoms.res_id==key[1])&(atoms.atom_name=='N')]
                c=ca.get(previous)
                broken=key[1]!=previous[1]+1 or c is None or len(n)!=1 or (np.linalg.norm(c-n[0])>2.0 and (key[0],previous[1],key[1]) not in force_join)
            if broken:chain=top.addChain(key[0])
            res=top.addResidue(str(a.res_name),chain,str(key[1]),key[2]);previous=key
        top.addAtom(str(a.atom_name),app.element.Element.getBySymbol(str(a.element).title()),res)
        pos.append(a.coord/10.)
        if str(a.atom_name)=='C':ca[key]=a.coord.copy()
    top.createStandardBonds();top.createDisulfideBonds(np.asarray(pos)*unit.nanometer)
    return top,np.asarray(pos)*unit.nanometer


def _as_atoms(top,positions):
    import biotite.structure as struc
    from openmm import unit
    aa=list(top.atoms());out=struc.AtomArray(len(aa));out.coord=np.asarray(positions.value_in_unit(unit.angstrom),np.float32)
    for i,a in enumerate(aa):
        out.chain_id[i]=a.residue.chain.id;out.res_id[i]=int(a.residue.id);out.ins_code[i]=a.residue.insertionCode
        out.res_name[i]=a.residue.name;out.atom_name[i]=a.name;out.element[i]=a.element.symbol.upper();out.hetero[i]=False
    return out


def repair(atoms,md,*,seed=17,sidechain_only=False):
    """Return repaired heavy atoms, QC and per-residue provenance; raises on QC failure."""
    sys.path.insert(0,str(FIXER_SITE))
    import openmm as mm
    from openmm import app,unit
    from pdbfixer import PDBFixer
    from pdbfixer.pdbfixer import Sequence
    sys.path.remove(str(FIXER_SITE))
    if not str(mm.__file__).startswith(str(FIXER_SITE)):
        raise RuntimeError('OpenMM must come from ibuilder-andd-v1: '+str(mm.__file__))
    from jaxpropka.parameters import THREE,ALPHABET
    from pkabench.runtime import require_compute
    require_compute();random.seed(seed);np.random.seed(seed)
    mm.Platform.getPlatformByName('CPU').setPropertyDefaultValue('Threads','1')
    platform=mm.Platform.getPlatformByName('CPU')
    # PDBFixer constructor loads bundled canonical templates; no CCD/network use.
    initial=io.StringIO();top,pos=_topology(atoms);app.PDBxFile.writeFile(top,pos,initial,keepIds=True);initial.seek(0)
    fixer=PDBFixer(pdbxfile=initial,platform=platform);fixer.topology=top;fixer.positions=pos
    aa=dict(zip(ALPHABET,THREE));seqs={s['chain']:s['sequence'] for s in md['evidence']['sequences']}
    scopes={s['chain']:s.get('retained_source_intervals',[(1,len(s['sequence']))]) for s in md['evidence']['sequences']}
    fixer.sequences=[Sequence(c,[aa.get(x,'UNK') for x in seqs[c][min(a for a,b in scopes[c])-1:max(b for a,b in scopes[c])]]) for c in seqs]
    fixer.findMissingResidues()
    detected=copy.deepcopy(fixer.missingResidues);allowed={};filled=[]
    chains=list(top.chains())
    for d in md['evidence']['defects']:
        if sidechain_only or not is_short(d):continue
        chain=next(c for c in chains if c.id==d['chain']);rr=list(chain.residues())
        index=sum(int(r.id)<d['start'] for r in rr)
        names=[aa.get(x) for x in seqs[d['chain']][d['start']-1:d['end']]]
        if None in names or len(names)!=d['length']:raise ValueError('Unknown/missing sequence identity: '+repr(d))
        key=(chain.index,index)
        if detected.get(key)!=names:raise ValueError('PDBFixer sequence alignment differs from v7 sequence record: '+repr((key,names,detected.get(key))))
        allowed[key]=names;filled.append(copy.deepcopy(d))
    # Drop every long gap and every intentional scope omission after detection.
    fixer.missingResidues=allowed
    fixer.findMissingAtoms();fixer.addMissingAtoms(seed=seed)
    heavy=_as_atoms(fixer.topology,fixer.positions)
    original={atomkey(a):a for a in atoms};new={atomkey(a):a for a in heavy}
    if len(new)!=len(heavy) or not original.keys()<=new.keys():raise ValueError('Repair removed or renamed native heavy atoms')
    for k,a in original.items():
        if new[k].res_name!=a.res_name or not np.allclose(new[k].coord,a.coord,rtol=0,atol=0.00002):raise ValueError('PDBFixer changed observed identity/coordinate')
    expected={(d['chain'],p,'') for d in filled for p in range(d['start'],d['end']+1)}
    actual={atomkey(a)[:3] for a in heavy}-{k[:3] for k in original}
    if actual!=expected:raise ValueError('Repair added residues outside short-gap policy')
    # Rebuild topology without bonds across any long/unresolved geometric break.
    joins={(d['chain'],p,p+1) for d in filled for p in range(d['start']-1,d['end']+1)}
    top,pos=_topology(heavy,split=True,force_join=joins)
    s=io.StringIO();app.PDBxFile.writeFile(top,pos,s,keepIds=True);s.seek(0)
    caps=PDBFixer(pdbxfile=s,platform=platform);caps.topology=top;caps.positions=pos;caps.missingResidues={}
    caps.findMissingAtoms();caps.addMissingAtoms(seed=seed)
    ff=app.ForceField('amber14-all.xml')
    modeller=app.Modeller(caps.topology,caps.positions)
    # Energy hydrogens only. Canonical identities and pKAI heavy input do not change.
    modeller.addHydrogens(ff,pH=7.0,platform=platform)
    system=ff.createSystem(modeller.topology,nonbondedMethod=app.NoCutoff,constraints=None,removeCMMotion=False)
    restraint=mm.CustomExternalForce('0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)')
    restraint.addGlobalParameter('k',RESTRAINT_K)
    for n in ['x0','y0','z0']:restraint.addPerParticleParameter(n)
    energy_atoms=list(modeller.topology.atoms());reference={}
    # Fixed v2 protocol: backbone only, two observed flanking residues per side.
    flanks=set()
    native_res={atomkey(a)[:3] for a in atoms}
    for d in filled:
        if d['kind']!='internal_gap':continue
        observed=sorted(k[1] for k in native_res if k[0]==d['chain'])
        before=[p for p in observed if p<d['start']][-2:]
        after=[p for p in observed if p>d['end']][:2]
        flanks.update((d['chain'],p,'') for p in before+after)
    released=set()
    backbone={'N','CA','C','O','OXT'}
    for a in energy_atoms:
        k=(a.residue.chain.id,int(a.residue.id),a.residue.insertionCode,a.name)
        if k in original:
            reference[k]=a.index
            if k[:3] in flanks and k[3] in backbone:released.add(k)
            else:
                xyz=np.asarray(original[k].coord,float)/10.;restraint.addParticle(a.index,xyz.tolist())
    system.addForce(restraint)
    # Newly constructed peptides start in trans; avoid minimisation trapping cis templates.
    omega_force=mm.CustomTorsionForce('omega_k*(1+cos(theta))')
    omega_force.addGlobalParameter('omega_k',1000.)
    atom_indices={(a.residue.chain.id,int(a.residue.id),a.name):a.index for a in energy_atoms}
    for chain,left,right in sorted(joins):
        kk=[(chain,left,'CA'),(chain,left,'C'),(chain,right,'N'),(chain,right,'CA')]
        if all(k in atom_indices for k in kk):omega_force.addTorsion(*(atom_indices[k] for k in kk),[])
    omega_force_index=system.addForce(omega_force)
    for force in system.getForces():
        if isinstance(force,(mm.NonbondedForce,mm.CustomGBForce)):force.setForceGroup(1)
    native_masses={i:system.getParticleMass(i) for k,i in reference.items() if k not in released}
    for i in native_masses:system.setParticleMass(i,0)
    integ=mm.VerletIntegrator(.001*unit.picoseconds);context=mm.Context(system,integ,platform,{'Threads':'1'})
    context.setPositions(modeller.positions)
    # Resolve template bond/angle distortions before turning on steep LJ/GB forces.
    integ.setIntegrationForceGroups(1)
    mm.LocalEnergyMinimizer.minimize(context,tolerance=10*unit.kilojoule_per_mole/unit.nanometer,maxIterations=500)
    integ.setIntegrationForceGroups(-1)
    mm.LocalEnergyMinimizer.minimize(context,tolerance=10*unit.kilojoule_per_mole/unit.nanometer,maxIterations=1000)
    initial_relaxed=context.getState(getPositions=True).getPositions()
    del context,integ
    system.removeForce(omega_force_index)
    for i,mass in native_masses.items():system.setParticleMass(i,mass)
    integ=mm.VerletIntegrator(.001*unit.picoseconds);context=mm.Context(system,integ,platform,{'Threads':'1'})
    context.setPositions(initial_relaxed)
    mm.LocalEnergyMinimizer.minimize(context,tolerance=10*unit.kilojoule_per_mole/unit.nanometer,maxIterations=100)
    state=context.getState(getPositions=True,getEnergy=True);energy=float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    if not np.isfinite(energy):raise ValueError('Nonfinite Amber14 energy')
    relaxed=_as_atoms(modeller.topology,state.getPositions(asNumpy=True));relaxed=relaxed[relaxed.element!='H']
    # Cap-only atoms are discarded; real new terminal OXT is retained by the same termini rule.
    keep=[]
    for a in relaxed:
        k=atomkey(a);is_real_cterm=k[1]==len(seqs[k[0]])
        keep.append(k in new and (k[3]!='OXT' or k in original or is_real_cterm))
    relaxed=relaxed[np.asarray(keep)]
    old=np.asarray([original[k].coord for k in reference]);newxyz={atomkey(a):a.coord for a in relaxed}
    delta=np.asarray([newxyz[k] for k in reference])-old
    rmsd=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))));maxmove=float(np.linalg.norm(delta,axis=1).max())
    qc=dict(observed_heavy_rmsd_A=rmsd,observed_heavy_max_move_A=maxmove,
        clashes_native=clashes(atoms),clashes_completed=clashes(heavy),clashes_relaxed=clashes(relaxed),
        energy_kJ_mol=energy,filled_gaps=filled,dropped_missing_residue_entries=len(detected)-len(allowed),
        new_heavy_atoms=len(relaxed)-len(atoms),restraint_k_kJ_mol_nm2=RESTRAINT_K,solvent='vacuum',
        ff='amber14-all.xml',platform='CPU',minimization_max_iterations=1600,bonded_prepass_iterations=500,initial_fixed_native_iterations=1000,final_restrained_iterations=100,initial_modelled_peptide_trans_steering_k_kJ_mol=1000.,steering_removed_for_final_Amber=True,
        openmm_version=mm.__version__,openmm_path=str(mm.__file__),pdbfixer_version='1.12.0')
    flank_delta=np.asarray([newxyz[k]-original[k].coord for k in reference if k[:3] in flanks])
    flank_rmsd=float(np.sqrt(np.mean(np.sum(flank_delta**2,axis=1)))) if len(flank_delta) else 0.
    qc.update(flanking_residue_rmsd_A=flank_rmsd,released_backbone_atoms=len(released),
        flanking_residues=[list(k) for k in sorted(flanks)],repair_protocol='sidechain_only' if sidechain_only else 'fixed_two_flank_backbone_rescue')
    if flank_rmsd>1.:raise RepairFailure('Flanking-residue RMSD >1.0 A',qc)
    if rmsd>.2:raise RepairFailure('Observed-heavy RMSD >0.2 A',qc)
    # Filled gaps must have peptide geometry on BOTH flanks and inside the fill.
    xyz={atomkey(a):a.coord.astype(float) for a in relaxed};peptides=[]
    def angle(x,y,z):
        a=x-y;b=z-y;return float(np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
    for d in filled:
        for p in range(d['start']-1,d['end']+1):
            ck=(d['chain'],p,'','C');nk=(d['chain'],p+1,'','N')
            if ck not in xyz or nk not in xyz:continue
            c,n=xyz[ck],xyz[nk];length=float(np.linalg.norm(c-n))
            ca=xyz[(d['chain'],p,'','CA')];cb=xyz[(d['chain'],p+1,'','CA')]
            alpha,beta=angle(ca,c,n),angle(c,n,cb)
            b1=c-ca;b2=n-c;b3=cb-n
            v=np.cross(b1,b2);w=np.cross(b2,b3)
            omega=float(np.degrees(np.arctan2(np.dot(np.cross(v,w),b2/np.linalg.norm(b2)),np.dot(v,w))))
            next_name=str(relaxed.res_name[np.flatnonzero((relaxed.chain_id==d['chain'])&(relaxed.res_id==p+1))[0]])
            peptides.append(dict(next_residue=next_name,chain=d['chain'],left=p,right=p+1,CN_A=length,CA_C_N_deg=alpha,C_N_CA_deg=beta,omega_deg=omega))
    qc['filled_gap_peptides']=peptides
    if any(not (1.15<=p['CN_A']<=1.55 and 95<=p['CA_C_N_deg']<=145 and 95<=p['C_N_CA_deg']<=145
        and (abs(p['omega_deg'])>=150 or p['next_residue']=='PRO' and abs(p['omega_deg'])<=30)) for p in peptides):
        raise RepairFailure('Filled-gap peptide geometry failed: '+repr(peptides),qc)
    provenance=[]
    native_res={k[:3] for k in original}
    for key in dict.fromkeys(atomkey(a)[:3] for a in relaxed):
        added=[atomkey(a)[3] for a in relaxed if atomkey(a)[:3]==key and atomkey(a) not in original]
        flag='modelled_residue' if key not in native_res else 'rebuilt_sidechain' if added else 'native'
        provenance.append(dict(chain=key[0],number=key[1],insertion=key[2],provenance=flag,added_atoms=added))
    del context,integ
    return relaxed,qc,provenance


def resite(atoms,md,provenance,*,preserve_short_gaps=False):
    """Replay v7 sites, deleting ONLY successfully repaired defect entries."""
    from jaxpropka.topology import load_topology
    from .sabdab_labels import make_sites
    from .prep import missing_atoms
    topology=load_topology(atoms,gap_policy='cap',freeze_disulfides=True)
    evidence=copy.deepcopy(md['evidence']);lookup={};missing=missing_atoms(topology)
    evidence['atoms']=[]
    for i,k in enumerate(topology.keys):
        key=(k.chain,k.number,k.insertion);lookup[key]=topology.residue(i)
        evidence['atoms'].append(dict(key=list(key),label_seq_id=k.number,missing_atoms=missing.get(i,[])))
    evidence['defects']=[d for d in evidence['defects'] if d['kind']!='missing_atoms' and (preserve_short_gaps or not is_short(d))]
    if missing:raise ValueError('Residual missing standard heavy atoms after repair')
    real=set();known=set();seqs={s['chain']:s['sequence'] for s in evidence['sequences']}
    for c,s in seqs.items():
        ids=[k for k in lookup if k[0]==c]
        for key,group in [(min(ids,key=lambda k:k[1]),'NTERM'),(max(ids,key=lambda k:k[1]),'CTERM')]:
            known.add((*key,group))
            if (group=='NTERM' and key[1]==1 or group=='CTERM' and key[1]==len(s)) and s[key[1]-1]!='X':real.add((*key,group))
    meta=md['structure'];sites=make_sites(topology,meta,evidence,real,known,lookup)
    flags={(p['chain'],p['number'],p['insertion']):p for p in provenance}
    from .sabdab_labels import GROUP_ATOMS
    for s in sites:
        p=flags[(s['chain'],s['resnum'],s['icode'])]
        s['provenance']=p['provenance']
        s['functional_atoms_rebuilt']=bool(set(p['added_atoms'])&set(GROUP_ATOMS[s['group']]))
        s['modelled_residue']=p['provenance']=='modelled_residue'
    return topology,sites,evidence,real,known
