"""Replay frozen AF atoms for teacher preparation, without changing view releases.

These are teacher inputs, not experimental apo structures or training approval.
The stored transform and correspondence are authoritative: no alignment is refit.
"""
import hashlib
import json

import numpy as np

from pkatrain.afdb_augmentation import parse_model


def receipt_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def reconstruct(row,native,frame,donor_frame):
    meta,arrays=frame['metadata'],frame['arrays']
    if (meta['unit_id']!=row['unit_id'] or meta['native_context_sha256']!=row['native_context_sha256']
        or receipt_hash(native['keys'])!=meta['native_keys_sha256']
        or receipt_hash(meta['chain_fits'])!=meta['mapping_receipt_sha256']):
        raise ValueError('Native identity or mapping receipt changed')
    donors={d['chain']:d for d in meta['donor_artifacts']}
    reports={r['chain']:r for r in meta['chain_fits']}
    result=[{k:np.array(v) for k,v in r.items()} for r in native['residues']]
    source=np.zeros(len(result),np.int8);offset=0
    for chain in row['chains']:
        count=chain['residues'];d=donors.get(chain['chain'])
        if d is not None:
            donor=donor_frame(d['accession']);raw=donor['arrays']['cif'].tobytes()
            if (donor['metadata']['model_sha256']!=d['model_sha256']
                or hashlib.sha256(raw).hexdigest()!=d['model_sha256']
                or donor['metadata']['donor_id']!=d['donor_id']):
                raise ValueError('Donor artifact changed')
            sequence,residues,_=parse_model(raw);report=reports[chain['chain']]
            if (not report['accepted'] or report['native_sequence_sha256']!=hashlib.sha256(chain['sequence'].encode()).hexdigest()
                or report['donor_sequence_sha256']!=hashlib.sha256(sequence.encode()).hexdigest()):
                raise ValueError('Donor correspondence changed')
            transform=report['transform'];center=np.asarray(transform['center'])
            rotation=np.asarray(transform['rotation']);reference=np.asarray(transform['reference'])
            for i,j in report['mapping_pairs']:
                same=chain['sequence'][i]==sequence[j]
                result[offset+i]={k:((v-center)@rotation+reference).astype(np.float32)
                    for k,v in residues[j].items() if (same or k in {'N','CA','C','O','CB'})
                    and not (k=='CB' and chain['sequence'][i]=='G')}
                source[offset+i]=1 if same else 2
        offset+=count
    if offset!=len(result) or not np.array_equal(source,arrays['residue_source']):
        raise ValueError('Residue provenance differs from released view')
    backbone=np.asarray([[r[k] for k in ['N','CA','C','O']] for r in result],np.float32)
    shifted=backbone.copy()
    if row['source']!='pkpdb':shifted[arrays['biological_side']==1]+=np.array([1000,0,0],np.float32)
    if not np.array_equal(shifted.reshape(-1,12),arrays['backbone'][:,:12]):
        raise ValueError('Replayed atoms differ from released view backbone')
    return result


def atom_array(residues,names,keys):
    import biotite.structure as struc
    records=[(key,name,atom,xyz) for r,name,key in zip(residues,names,keys) for atom,xyz in r.items()]
    atoms=struc.AtomArray(len(records))
    atoms.coord=np.asarray([r[3] for r in records],np.float32)
    atoms.chain_id=np.asarray([r[0][0] for r in records]);atoms.res_id=np.asarray([r[0][1] for r in records])
    atoms.ins_code=np.asarray([r[0][2] for r in records]);atoms.res_name=np.asarray([r[1] for r in records])
    atoms.atom_name=np.asarray([r[2] for r in records]);atoms.element=np.asarray([r[2][0] for r in records])
    return atoms


def remove_internal_donor_oxt(atoms,keys,source):
    """A fragment donor's terminal oxygen cannot remain on a peptide carbon.

    Remove only AF-identical donor OXT at an explicitly formed same-chain
    peptide bond. Native atoms and oxygen at true/broken segment ends survive.
    Every removal is an explicit change to the teacher preparation, not views.
    """
    import biotite.structure as struc
    origins={tuple(k):int(s) for k,s in zip(keys,source)}
    keep=np.ones(len(atoms),bool);removed=[]
    starts=struc.get_residue_starts(atoms,add_exclusive_stop=True)
    for index,(s,e) in enumerate(zip(starts[:-2],starts[1:-1])):
        following=atoms[e:starts[index+2]];current=atoms[s:e]
        if current.chain_id[0]!=following.chain_id[0]:continue
        carbon=current.coord[current.atom_name=='C'];nitrogen=following.coord[following.atom_name=='N']
        if len(carbon)!=1 or len(nitrogen)!=1 or not .8<float(np.linalg.norm(carbon[0]-nitrogen[0]))<1.9:continue
        oxt=np.flatnonzero(current.atom_name=='OXT')
        if not len(oxt):continue
        key=(str(current.chain_id[0]),int(current.res_id[0]),str(current.ins_code[0]).strip())
        if origins[key]!=1:raise ValueError('Internal OXT is not a removable AF donor atom')
        keep[s+oxt]=False
        removed.extend(dict(key=list(key),atom='OXT',coord=current.coord[i].tolist(),
            reason='AF_fragment_terminal_oxygen_at_formed_peptide_bond') for i in oxt)
    return atoms[keep],removed


def assembly_chains(row):
    if row['source']=='pkpdb':return {'assembly':[c['chain'] for c in row['chains']]}
    result={side:[c['chain'] for c in row['chains'] if c['side']==side] for side in ['A','B']}
    if not all(result.values()):raise ValueError('Paired unit lacks a biological side')
    return result


def missing_heavy(atoms):
    import biotite.structure as struc
    from jaxpropka.geometry import _template
    from functools import lru_cache
    template=lru_cache(None)(_template)
    missing=[]
    for residue in struc.residue_iter(atoms):
        absent=set(template(str(residue.res_name[0]))[0])-{'OXT'}-set(residue.atom_name)
        if absent:missing.append([str(residue.chain_id[0]),int(residue.res_id[0]),str(residue.ins_code[0]),sorted(absent)])
    return missing


def export_teacher(atoms,real,path):
    from .prep import export_pdb
    from .pkai_termini import add_termini
    mapping=export_pdb(atoms,path);reverse={v:k for k,v in mapping.items()}
    nterm=[reverse[k[:3]] for k in real if k[3]=='NTERM' and k[:3] in reverse]
    cterm=[reverse[k[:3]] for k in real if k[3]=='CTERM' and k[:3] in reverse]
    text,assigned=add_termini(path.read_text(),nterm,cterm);path.write_text(text)
    return dict(residues=[[c,n,*key] for (c,n),key in mapping.items()],
        termini=[[c,n,kind,oc,on] for (c,n),(kind,oc,on) in assigned.items()])
