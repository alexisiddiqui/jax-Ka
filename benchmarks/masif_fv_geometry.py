"""Geometry and mmCIF I/O adapted from the existing pool-v5 Fv check.

Role evidence belongs to masif_partner_units; these helpers do not classify
chains from names, UniProt identifiers or proximity.
"""
from collections import OrderedDict
from difflib import SequenceMatcher
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np


def sequence(residues):return ''.join(r['letter'] for r in residues)


def ca(residues):
    return np.asarray([next((p for name,element,p in r['atoms'] if name=='CA'),[float('nan')]*3) for r in residues],float).reshape(-1,3)


@lru_cache(maxsize=16)
def read_chains(path):
    import gemmi
    structure=gemmi.read_structure(str(path))
    if not len(structure):raise ValueError('empty mmCIF model')
    chains=OrderedDict()
    for chain in structure[0]:
        residues=chains.setdefault(chain.name,[]);seen=set()
        for residue in chain:
            tab=gemmi.find_tabulated_residue(residue.name)
            if not tab.is_amino_acid():continue
            key=(chain.name,residue.seqid.num,residue.seqid.icode.strip())
            if key in seen:raise ValueError('duplicate author residue identity: '+str(key))
            seen.add(key);atoms={};scores={}
            for atom in residue:
                if atom.element.name.upper() in ('H','D'):continue
                score=(float(atom.occ),atom.altloc=='\x00',atom.altloc=='A')
                if atom.name not in atoms or score>scores[atom.name]:
                    xyz=[float(atom.pos.x),float(atom.pos.y),float(atom.pos.z)]
                    if not np.isfinite(xyz).all():raise ValueError('nonfinite input coordinates')
                    atoms[atom.name]=(atom.name,atom.element.name.upper(),xyz);scores[atom.name]=score
            if atoms:residues.append(dict(key=list(key),name=residue.name,letter=tab.one_letter_code.upper(),atoms=list(atoms.values())))
    return {name:rows for name,rows in chains.items() if rows}


@lru_cache(maxsize=16)
def declared_sequences(path):
    """Deposited full polypeptide sequences, including unobserved domains."""
    import gemmi
    block=gemmi.cif.read(str(path)).sole_block();sequences={};entities={}
    for row in block.find('_entity_poly.',['entity_id','type','pdbx_seq_one_letter_code_can']):
        entity,kind,raw=[gemmi.cif.as_string(x) for x in row]
        if kind.startswith('polypeptide'):
            seq=''.join(c for c in raw.upper() if c.isalpha())
            if seq:sequences[entity]=seq
    for row in block.find('_atom_site.',['auth_asym_id','label_entity_id']):
        chain,entity=[gemmi.cif.as_string(x) for x in row]
        if entity in sequences:entities.setdefault(chain,set()).add(entity)
    return dict(sequences=sequences,chain_entities={k:sorted(v) for k,v in entities.items()})


@lru_cache(maxsize=64)
def partner(entry,state):
    from masif_partner_units import read_partner_maps
    entry=Path(entry);mapping=read_partner_maps(entry)[state]
    keys={(str(c),int(n),'' if str(ins) in ('.','?') else str(ins)) for _,_,c,n,ins in mapping}
    residues=[r for rows in read_chains(str(entry/'AB.cif.gz')).values() for r in rows if tuple(r['key']) in keys]
    found={tuple(r['key']) for r in residues}
    if found!=keys:raise ValueError('partner map has absent/nonprotein residues: '+str(sorted(keys-found)[:5]))
    if not residues:raise ValueError('empty mapped protein partner')
    return residues


@lru_cache(maxsize=8192)
def sequence_pairs(a,b):
    pairs=[]
    for block in SequenceMatcher(None,a,b,autojunk=False).get_matching_blocks():pairs.extend((block.a+k,block.b+k) for k in range(block.size))
    return pairs


def matched(residues,other,min_coverage=.9):
    pairs=sequence_pairs(sequence(residues),sequence(other))
    if len(pairs)<min_coverage*len(residues):raise ValueError('sequence match covers less than 90 percent of PINDER query')
    return pairs


def kabsch(source,target):
    source=np.asarray(source,float);target=np.asarray(target,float)
    if source.shape!=target.shape or source.ndim!=2 or source.shape[1]!=3 or len(source)<3:
        raise ValueError('insufficient matched superposition anchors')
    if not np.isfinite(source).all() or not np.isfinite(target).all():raise ValueError('nonfinite superposition anchors')
    p=source.mean(0);q=target.mean(0);u,_,vt=np.linalg.svd((source-p).T@(target-q))
    rotation=vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T;translation=q-rotation@p
    rmsd=float(np.sqrt(np.mean(np.sum((source@rotation.T+translation-target)**2,axis=1))))
    return rotation,translation,rmsd


def transform(residues,rotation,translation):
    return [dict(r,atoms=[(name,element,(rotation@np.asarray(xyz)+translation).tolist()) for name,element,xyz in r['atoms']]) for r in residues]


def antigen_frame(own,other):
    pairs=matched(own,other)
    if len(pairs)<.9*len(other):raise ValueError('partner antigen is a different observed sequence extent')
    a=ca(own)[[i for i,j in pairs]];b=ca(other)[[j for i,j in pairs]];finite=np.isfinite(a).all(1)&np.isfinite(b).all(1)
    if not finite.any():raise ValueError('no shared antigen CA anchors')
    distance=np.linalg.norm(a[finite]-b[finite],axis=1);rmsd=float(np.sqrt(np.mean(distance**2)))
    if float(distance.max())>.002:raise ValueError('PINDER antigen frames are not identical: RMSD %.6f A'%rmsd)
    return dict(rmsd_A=rmsd,anchors=int(finite.sum()),max_CA_difference_A=float(distance.max()))


def variable_ca(residues,reference,domains,family):
    allowed={'H'} if family=='H' else {'K','L'}
    domain=[d for d in domains if d['chain_type'] in allowed]
    if len(domain)!=1:raise ValueError('variable-domain geometry requires one complementary ANARCI domain')
    domain=domain[0];pairs=sequence_pairs(sequence(residues),reference);points=ca(residues)
    selected=[i for i,j in pairs if int(domain['start'])<=j<=int(domain['end']) and np.isfinite(points[i]).all()]
    if not selected:raise ValueError('no observed CA in the numbered variable domain')
    return points[selected]


def fv_geometry(own,other,own_reference,own_domains,other_reference,other_domains,own_family,rmsd):
    if not np.isfinite(rmsd) or rmsd>2.:raise ValueError('superposition RMSD exceeds 2 A: '+str(rmsd))
    a=variable_ca(own,own_reference,own_domains,own_family)
    b=variable_ca(other,other_reference,other_domains,'L' if own_family=='H' else 'H')
    distance=float(np.linalg.norm(a[:,None]-b[None,:],axis=-1).min())
    if not 3.<=distance<=8.:raise ValueError('VH-VL CA minimum outside 3-8 A: '+str(distance))
    return dict(superposition_rmsd_A=float(rmsd),VH_VL_min_CA_A=distance,
        own_variable_CA=len(a),complement_variable_CA=len(b))


def equivalent(a,b):
    """Same PDB/antigen frame and overlapping cognate H/L coordinates."""
    for role in ['H','L','Ag']:
        x=a[role];y=b[role]
        # Missing observed residues can differ; substitutions at a shared
        # author position describe different chemical units, not duplicates.
        shared={(r['key'][1],r['key'][2]):r['name'] for r in x}
        if any((r['key'][1],r['key'][2]) in shared and shared[r['key'][1],r['key'][2]]!=r['name'] for r in y):return False
        try:pairs=matched(x,y)
        except ValueError:return False
        if len(pairs)<.9*len(y):return False
        q=ca(x)[[i for i,j in pairs]];r=ca(y)[[j for i,j in pairs]];good=np.isfinite(q).all(1)&np.isfinite(r).all(1)
        if not good.any():return False
        rmsd=float(np.sqrt(np.mean(np.sum((q[good]-r[good])**2,axis=1))))
        if rmsd>(.002 if role=='Ag' else .5):return False
    return True


def write_structure(components,path):
    """Write one model, no new atoms; maps keep original author identities."""
    import gemmi
    structure=gemmi.Structure();structure.name='whole_fv';model=gemmi.Model('1');maps={'A':[],'B':[],'AB':[]};provenance=[];sides=[]
    for role,name,rows,side in [('H','H',components['H'],0),('L','L',components['L'],0),('Ag','G',components['Ag'],1)]:
        chain=gemmi.Chain(name)
        for i,row in enumerate(rows,1):
            residue=gemmi.Residue();residue.name=row['name'];residue.seqid=gemmi.SeqId(i,' ');residue.het_flag='A'
            for atom_name,element,xyz in row['atoms']:
                atom=gemmi.Atom();atom.name=atom_name;atom.element=gemmi.Element(element);atom.pos=gemmi.Position(*xyz);atom.occ=1.;atom.b_iso=0.;residue.add_atom(atom)
            chain.add_residue(residue);record=[name,i,name,i,''];maps['AB'].append(record);maps['A' if side==0 else 'B'].append(record)
            provenance.append(dict(output=[name,i,''],source=row['key'],role=role,side=side));sides.append(side)
        model.add_chain(chain)
    structure.add_model(model);structure.setup_entities();document=structure.make_mmcif_document();raw=document.as_string().encode()
    # A single compressed mmCIF and one metadata file per entry bounds inodes.
    with Path(path).open('wb') as stream:
        with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as gz:gz.write(raw)
    return dict(maps=maps,provenance_residues=provenance,side_by_residue=sides,
        chains=dict(H='antibody-heavy',L='antibody-light',G='antigen'),
        observed_residues={role:len(rows) for role,rows in components.items()})
