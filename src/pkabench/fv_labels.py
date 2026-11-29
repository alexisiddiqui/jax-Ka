"""Step-2 fixed-coordinate pKAI labels for the immutable whole-Fv structures.

Reuses v1's export_pdb, released CPU pKAI API, terminus conversion and SASA
protocol. This is a labels-only staging release; it does not enable training
masks, curate pool-v6, change graph losses or modify the structure release.
"""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

from .runtime import atomic_json, digest, require_compute

VERSION = 'pinder-pkai-fv-labels-v1'
MODELS = {'pkai': 'pKAI', 'pkai_plus': 'pKAI+'}
SIDES = {'H': 'A', 'L': 'A', 'G': 'B'}
GROUP_ATOMS = {'ASP': ('OD1','OD2'), 'GLU': ('OE1','OE2'),
    'HIS': ('ND1','NE2'), 'CYS': ('SG',), 'TYR': ('OH',), 'LYS': ('NZ',),
    'ARG': ('NE','NH1','NH2'), 'NTERM': ('N',), 'CTERM': ('O','OXT')}
MAX_ASA = dict(ALA=129,ARG=274,ASN=195,ASP=193,CYS=167,GLN=225,GLU=223,
    GLY=104,HIS=224,ILE=197,LEU=201,LYS=236,MET=224,PHE=240,PRO=159,
    SER=155,THR=172,TRP=285,TYR=263,VAL=174)
FAR_A = 15.01  # Beyond the 15 A teacher cutoff, allowing for PDB rounding.


def read(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else Path(path).open()) as f:
        return json.load(f)


def checked(path, expected):
    if digest(path) != expected: raise ValueError('input hash changed: '+str(path))


def code_pins():
    here = Path(__file__).parent
    return {str(p): digest(p) for p in [Path(__file__),here/'pkai_termini.py',
        here/'prep.py',here/'site_weights.py']}


def old_entry(runtime, rid): return Path(runtime)/'pretraining/pinder-pkai-v1/entries'/rid


def register(runtime, structures, output, shards=16):
    require_compute()
    structures=Path(structures); output=Path(output)
    if (output/'manifest.json').exists(): raise ValueError('label manifest already exists')
    if any((output/'entries').glob('*')): raise ValueError('entries must be new and empty')
    manifest=read(structures/'manifest.json'); verification=read(structures/'verification.json')
    if verification['status']!='passed': raise ValueError('step 1 must pass verification')
    checked(structures/'manifest.json',verification['manifest_sha256'])
    entries=[]; inputs={str(structures/'manifest.json'):digest(structures/'manifest.json'),
        str(structures/'verification.json'):digest(structures/'verification.json')}
    for pin in manifest['source_inputs'].values():
        checked(pin['path'],pin['sha256']);inputs[pin['path']]=pin['sha256']
    for row in manifest['entries']:
        entry=structures/'entries'/row['id']
        for name,sha in [('AB.cif.gz',row['cif_sha256']),('structure.json',row['structure_sha256'])]:
            checked(entry/name,sha);inputs[str(entry/name)]=sha
        metadata=read(entry/'structure.json')
        originals=set(row['source_record_ids'])
        if metadata['source_kind']=='pinder-partner-antigen': originals.add(metadata['assembly']['partner_entry'])
        for rid in originals:
            for name in ['sites.json','labels.json','input_atom_mask.json.gz','AB.cif.gz','map_A.json','map_B.json']:
                path=old_entry(runtime,rid)/name;inputs[str(path)]=digest(path)
        if metadata['source_kind']=='rcsb-sequence-kabsch':
            path=structures/'rcsb'/(row['pdb_id']+'.cif.gz');inputs[str(path)]=digest(path)
        entries.append(dict(row,chosen_own_family=metadata['chosen_own_family']))
    package=Path(runtime)/'envs/pkai/lib/python3.11/site-packages/pkai'
    for name in ['pKAI.py','protein.py','residue.py','atom.py','models/pKAI_model.pt','models/pKAI+_model.pt']:
        path=package/name;inputs[str(path)]=digest(path)
    historical=Path(runtime)/'audits/pinder-label-v1/pkai_termini.py'
    if digest(historical)!=digest(Path(__file__).with_name('pkai_termini.py')):
        raise ValueError('terminus conversion must match v1 exactly')
    inputs[str(historical)]=digest(historical)
    pilot=[]
    for kind in ['pinder-partner-antigen','rcsb-sequence-kabsch']:
        for family in ['H','L']:
            candidates=[r for r in entries if r['source_kind']==kind and r['chosen_own_family']==family]
            if candidates: pilot.append(candidates[0]['id'])
    for split in ['val']:
        candidate=next(r for r in entries if split in r['splits'])
        pilot.append(candidate['id'])
    pilot.append(max(entries,key=lambda r:sum(r['observed_residues'].values()))['id'])
    frozen=dict(format=VERSION,stage=2,status='registered',structures=str(structures),runtime=str(runtime),
        entries=entries,shards=shards,pilot_ids=list(dict.fromkeys(pilot)),input_pins=inputs,code_pins=code_pins(),
        protocol=dict(states={'AB':['H','L','G'],'A':['H','L'],'B':['G']},partner_is_side=SIDES,
            models=MODELS,device='cpu',threads=1,cutoff_A=15,far_control_A=FAR_A,
            termini='v1 exact add_termini; source real-terminus evidence; deposited full sequence for recovered RCSB chain',
            coordinates='step-1 atoms unchanged; canonical v1 PDB export rounds only teacher interchange to 0.001 A',
            masks='disabled; assembly-wide gap/component curation deferred to step 4',
            no_new_atoms=True,no_gpu=True))
    output.mkdir(parents=True,exist_ok=True);(output/'entries').mkdir(exist_ok=True)
    atomic_json(output/'manifest.json',frozen)
    print(json.dumps(dict(entries=len(entries),pilot_ids=frozen['pilot_ids'],shards=shards)),flush=True)


def read_atoms(path):
    import numpy as np
    from biotite.structure.io import pdbx
    with gzip.open(path,'rt') as f:
        atoms=pdbx.get_structure(pdbx.CIFFile.read(f),model=1,altloc='occupancy',use_author_fields=True)
    return atoms[~np.isin(np.char.upper(atoms.element),['H','D'])]


def residue_key(atoms, i): return (str(atoms.chain_id[i]),int(atoms.res_id[i]),str(atoms.ins_code[i]).strip())


def residues(atoms):
    import biotite.structure as struc
    starts=struc.get_residue_starts(atoms,add_exclusive_stop=True)
    return {residue_key(atoms,s):atoms[s:e] for s,e in zip(starts[:-1],starts[1:])}


def source_evidence(runtime, rid):
    folder=old_entry(runtime,rid); evidence=read(folder/'input_atom_mask.json.gz')
    artificial={tuple(k) for k in evidence['artificial_terminal_keys']}
    return read(folder/'sites.json'),artificial


def terminal_sites(runtime, structures, metadata, res):
    """Never infer a true terminus from a gap or from chain renumbering."""
    real=set(); known=set(); source=metadata['chosen_source_record']
    for rid,roles in [(source,set(metadata['alias_residue_maps'][source]['parts']))]:
        old, artificial=source_evidence(runtime,rid)
        mapping={tuple(r['original']):tuple(r['output'])
            for role in roles for r in metadata['alias_residue_maps'][rid]['parts'][role]}
        for s in old:
            key=(s['chain'],s['resnum'],s['icode'])
            if key in mapping and s['group'] in ('NTERM','CTERM'):
                dest=(*mapping[key],s['group']);known.add(dest)
                if key not in artificial:real.add(dest)
    added='L' if metadata['chosen_own_family']=='H' else 'H'
    if metadata['source_kind']=='pinder-partner-antigen':
        donor=metadata['assembly']['partner_entry'];old,artificial=source_evidence(runtime,donor)
        mapping={tuple(r['source']):tuple(r['output']) for r in metadata['provenance_residues'] if r['role']==added}
        for s in old:
            key=(s['chain'],s['resnum'],s['icode'])
            if key in mapping and s['group'] in ('NTERM','CTERM'):
                dest=(*mapping[key],s['group']);known.add(dest)
                if key not in artificial:real.add(dest)
    else:
        # Full deposited polymer evidence, not the potentially truncated
        # observed reference used by ANARCI, determines true end positions.
        import re
        from biotite.structure.io import pdbx
        from biotite.sequence import ProteinSequence
        path=Path(structures)/'rcsb'/(metadata['pdb_id']+'.cif.gz')
        with gzip.open(path,'rt') as f:block=pdbx.CIFFile.read(f).block
        atom_site=block['atom_site'];chain=metadata['assembly']['RCSB_partner_chain']
        entities={str(e) for c,e in zip(atom_site['auth_asym_id'].as_array(str),atom_site['label_entity_id'].as_array(str)) if str(c)==chain}
        poly=block['entity_poly'];refs=[]
        for eid,seq in zip(poly['entity_id'].as_array(str),poly['pdbx_seq_one_letter_code_can'].as_array(str)):
            if str(eid) in entities:refs.append(''.join(re.sub(r'\([^)]*\)','X',str(seq)).split()).upper())
        chain_res=[(key,a) for key,a in res.items() if key[0]==added]
        # Modified residues remain chemically unchanged in the teacher input.
        # An unknown/blocked end (e.g. PCA) must not become an NTR amine simply
        # because it occupies position 1. Interior canonical anchors suffice.
        def letter(a):
            try:return ProteinSequence.convert_letter_3to1(str(a.res_name[0]))
            except KeyError:return 'X'
        observed=''.join(letter(a) for _,a in chain_res)
        for ref in refs:
            pairs=[(b.a+i,b.b+i) for b in SequenceMatcher(None,observed,ref,autojunk=False).get_matching_blocks() for i in range(b.size)]
            if len(pairs)<.9*len(observed): continue
            if (0,0) in pairs:real.add((*chain_res[0][0],'NTERM'))
            if (len(observed)-1,len(ref)-1) in pairs:real.add((*chain_res[-1][0],'CTERM'))
        known.update(real)
    return real,known


def environment(atoms):
    import numpy as np
    import biotite.structure as struc
    from scipy.spatial import cKDTree
    def rsa(a):
        sasa=struc.sasa(a,vdw_radii='ProtOr');sasa=np.where(np.isfinite(sasa),sasa,0.)
        sums=struc.apply_residue_wise(a,sasa,np.sum);starts=struc.get_residue_starts(a)
        return {residue_key(a,i):float(v)/MAX_ASA.get(str(a.res_name[i]),200) for i,v in zip(starts,sums)}
    bound=rsa(atoms);free={};distances={}
    for side in ['A','B']:
        mask=np.asarray([SIDES[str(c)]==side for c in atoms.chain_id]);free.update(rsa(atoms[mask]))
        dd=cKDTree(atoms.coord[~mask]).query(atoms.coord[mask])[0]
        for i,d in zip(np.flatnonzero(mask),dd):
            key=residue_key(atoms,i);distances[key]=min(distances.get(key,float('inf')),float(d))
    return bound,free,distances


def make_sites(atoms, real, known):
    from .site_weights import burial_weight,interface_weight
    res=residues(atoms);bound,free,dist=environment(atoms);sites=[]
    for key,a in res.items():
        name=str(a.res_name[0]);groups=([name] if name in GROUP_ATOMS else [])
        groups += [g for g in ['NTERM','CTERM'] if (*key,g) in known]
        for group in groups:
            complete=set(GROUP_ATOMS[group])<=set(map(str,a.atom_name));distance=dist[key];rf=free[key]
            sites.append(dict(chain=key[0],resnum=key[1],icode=key[2],group=group,restype=name,
                partner=SIDES[key[0]],side=0 if SIDES[key[0]]=='A' else 1,
                interface=distance<=10.,eligible=bool(complete and (group not in ['NTERM','CTERM'] or (*key,group) in real)),
                functional_atoms_complete=complete,true_terminus=(*key,group) in real if group in ['NTERM','CTERM'] else None,
                rsa_free=round(rf,4),rsa_bound=round(bound[key],4),partner_distance_A=round(distance,2),
                w_burial=round(float(burial_weight(rf)),4),w_interface=round(float(interface_weight(distance)),4),
                train_mask=False,eval_mask=False,mask_status='pending_assembly_curation_step4'))
    return sites


def export_states(atoms, real, directory):
    import numpy as np
    from .prep import export_pdb
    from .pkai_termini import add_termini
    mappings={}; texts={}
    for state,chains in [('AB',['H','L','G']),('A',['H','L']),('B',['G'])]:
        path=directory/(state+'.pdb');mapping=export_pdb(atoms[np.isin(atoms.chain_id,chains)],path)
        reverse={v:k for k,v in mapping.items()}
        nterm=[reverse[k[:3]] for k in real if k[3]=='NTERM' and k[:3] in reverse]
        cterm=[reverse[k[:3]] for k in real if k[3]=='CTERM' and k[:3] in reverse]
        text,assigned=add_termini(path.read_text(),nterm,cterm);path.write_text(text)
        mapping_rows=[[c,n,*v] for (c,n),v in mapping.items()]
        assigned_rows=[[c,n,kind,oc,on] for (c,n),(kind,oc,on) in assigned.items()]
        mappings[state]=dict(residues=mapping_rows,termini=assigned_rows)
        texts[state]=text
    return mappings,texts


def predict(request, destination):
    """Run in the SAME isolated pKAI environment as the v1 label build."""
    require_compute()
    import contextlib
    from importlib.util import find_spec
    import importlib.metadata
    sys.path.insert(0,str(Path(find_spec('pkai').origin).parent))
    from pKAI import pKAI
    from protein import Protein
    data=read(request);labels={m:{} for m in MODELS};errors=[];timings={};states={}
    for state in ['AB','A','B']:
        mapping=data['mappings'][state]
        forward={(c,int(n)):(oc,int(on),oi) for c,n,oc,on,oi in mapping['residues']}
        assigned={(c,int(n)):(kind,oc,int(on)) for c,n,kind,oc,on in mapping['termini']}
        pdb=str(Path(request).parent/(state+'.pdb'))
        supported=bool(list(Protein(pdb).iter_residues(titrable_only=True)))
        states[state]='predicted' if supported else 'empty_no_supported_sites'
        for method,model in MODELS.items():
            started=time.monotonic();rows=[]
            if not supported:
                labels[method][state]=[];timings[method+'_'+state]=time.monotonic()-started
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    result=pKAI(pdb,model_name=model,device='cpu',threads=1)
                for c,n,r,v in result:
                    if (c,int(n)) in assigned:
                        kind,oc,on=assigned[c,int(n)];key=forward[oc,on];group='NTERM' if kind=='NTR' else 'CTERM'
                    else:key=forward[c,int(n)];group=str(r)
                    value=float(v)
                    if not __import__('math').isfinite(value):raise ValueError('nonfinite pKAI output')
                    rows.append([*key,group,round(value,4)])
            except (RuntimeError,ZeroDivisionError,ValueError) as exc:
                errors.append([method,state,str(exc)[:400]])
                states[state]='prediction_failed_see_errors'
            labels[method][state]=rows;timings[method+'_'+state]=time.monotonic()-started
    atomic_json(destination,dict(**labels,errors=errors,termini=True,version=importlib.metadata.version('pKAI'),
        device='cpu',timings_s=timings,state_status=states))


def identical_residue(a,b):
    import numpy as np
    if str(a.res_name[0])!=str(b.res_name[0]):return False
    x={str(n):xyz for n,xyz in zip(a.atom_name,a.coord)};y={str(n):xyz for n,xyz in zip(b.atom_name,b.coord)}
    return x.keys()==y.keys() and all(np.allclose(x[n],y[n],atol=1.1e-5,rtol=0) for n in x)


def compare(runtime, metadata, atoms, labels):
    """Keep all mapped comparisons; mark strict control contexts explicitly."""
    import numpy as np
    from scipy.spatial import cKDTree
    res=residues(atoms);out=[];coverage=[]
    new={m:{st:{tuple(r[:4]):r[4] for r in rows} for st,rows in labels[m].items()} for m in MODELS}
    for rid,alias in metadata['alias_residue_maps'].items():
        folder=old_entry(runtime,rid);old=read(folder/'labels.json');old_res=residues(read_atoms(folder/'AB.cif.gz'))
        ag=alias['parts']['Ag'];family=next(k for k in alias['parts'] if k!='Ag');added='L' if family=='H' else 'H'
        mapping={tuple(r['original']):tuple(r['output']) for rows in alias['parts'].values() for r in rows}
        ag_mapping={tuple(r['original']):tuple(r['output']) for r in ag}
        def side_geometry(roles):
            pairs=[r for role in roles for r in alias['parts'][role]]
            old_chains={r['original'][0] for r in pairs}
            old_keys={k for k in old_res if k[0] in old_chains}
            output_chains={'G' if role=='Ag' else role for role in roles}
            new_keys={k for k in res if k[0] in output_chains}
            return (old_keys=={tuple(r['original']) for r in pairs}
                and new_keys=={tuple(r['output']) for r in pairs}
                and all(identical_residue(old_res[tuple(r['original'])],res[tuple(r['output'])]) for r in pairs))
        same_ag=side_geometry(['Ag']);same_pair=side_geometry(['Ag',family])
        part_map={tuple(row[2:]) for row in read(folder/'map_A.json')}
        antigen_state='A' if set(ag_mapping)<=part_map else 'B'
        trees={c:cKDTree(atoms.coord[atoms.chain_id==c]) for c in ['H','L']}
        for method in MODELS:
            for old_state,state in [('AB','AB'),(antigen_state,'B')]:
                matched=0;missing_new=0;unmapped=0
                for row in old[method][old_state]:
                    key=tuple(row[:3]);group=row[3]
                    if key not in ag_mapping:
                        if key[0] in {k[0] for k in ag_mapping}:unmapped+=1
                        continue
                    dest=ag_mapping[key];new_key=(*dest,group)
                    if new_key not in new[method][state]:missing_new+=1;continue
                    matched+=1;points=res[dest].coord
                    dL=float(trees['L'].query(points)[0].min());dAdded=float(trees[added].query(points)[0].min())
                    value=new[method][state][new_key];error=float(value-row[4])
                    out.append(dict(id=metadata['id'],source_id=rid,chosen_source=rid==metadata['chosen_source_record'],
                        method=method,state=state,source_state=old_state,source_key=list(row[:4]),output_key=list(new_key),
                        source_ab_family=family,antigen_geometry_identical=same_ag,pair_geometry_identical=same_pair,
                        distance_to_L_A=dL,distance_to_added_chain_A=dAdded,far_from_L=dL>FAR_A,
                        far_from_added_chain=dAdded>FAR_A,old_pka=row[4],new_pka=value,difference=error,
                        abs_difference=abs(error)))
                coverage.append(dict(source_id=rid,method=method,state=state,matched=matched,
                    missing_new=missing_new,unmapped=unmapped))
    return out,coverage


def archive(path, contents):
    with path.open('xb') as stream:
        with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as gz:
            with tarfile.open(fileobj=gz,mode='w') as tar:
                for name,value in contents.items():
                    raw=value.encode();info=tarfile.TarInfo(name);info.size=len(raw);info.mtime=0
                    tar.addfile(info,io.BytesIO(raw))


def work(output, index=None, pilot=False, ids=None):
    require_compute();output=Path(output);manifest=read(output/'manifest.json')
    if ids and not set(ids)<={r['id'] for r in manifest['entries']}:raise ValueError('unknown requested entry')
    if not pilot and not ids and (index is None or not 0<=index<manifest['shards']):raise ValueError('invalid shard index')
    for path,sha in manifest['code_pins'].items():checked(path,sha)
    chosen=[r for i,r in enumerate(manifest['entries']) if (r['id'] in ids if ids else r['id'] in manifest['pilot_ids'] if pilot else i%manifest['shards']==index)]
    failures=[];results=[]
    for row in chosen:
        started=time.monotonic();rid=row['id'];destination=output/'entries'/rid
        if (destination/'meta.json').exists():
            meta=read(destination/'meta.json')
            if meta['label_manifest_sha256']!=digest(output/'manifest.json'):raise ValueError('resume manifest mismatch')
            for name,sha in meta['outputs'].items():checked(destination/name,sha)
            results.append(dict(id=rid,status='already_verified'));continue
        try:
            source=Path(manifest['structures'])/'entries'/rid
            metadata=read(source/'structure.json')
            relevant={str(source/'AB.cif.gz'),str(source/'structure.json')}
            originals=set(row['source_record_ids'])
            if metadata['source_kind']=='pinder-partner-antigen':originals.add(metadata['assembly']['partner_entry'])
            for original in originals:
                relevant.update(str(old_entry(manifest['runtime'],original)/name) for name in ['AB.cif.gz','sites.json','labels.json','input_atom_mask.json.gz','map_A.json','map_B.json'])
            if metadata['source_kind']=='rcsb-sequence-kabsch': relevant.add(str(Path(manifest['structures'])/'rcsb'/(metadata['pdb_id']+'.cif.gz')))
            package=Path(manifest['runtime'])/'envs/pkai/lib/python3.11/site-packages/pkai'
            relevant.update(str(p) for p in package.glob('*.py'))
            relevant.update(str(p) for p in (package/'models').glob('*.pt'))
            for path,sha in manifest['input_pins'].items():
                if path in relevant:checked(path,sha)
            atoms=read_atoms(source/'AB.cif.gz');res=residues(atoms)
            if set(map(str,atoms.chain_id))!={'H','L','G'}:raise ValueError('expected H+L+G structure')
            real,known=terminal_sites(manifest['runtime'],manifest['structures'],metadata,res)
            sites=make_sites(atoms,real,known)
            with tempfile.TemporaryDirectory(prefix='fv-label-',dir=os.environ.get('TMPDIR')) as temporary:
                temporary=Path(temporary);mappings,texts=export_states(atoms,real,temporary)
                atomic_json(temporary/'request.json',dict(mappings=mappings))
                python=Path(manifest['runtime'])/'envs/pkai/bin/python'
                result=subprocess.run([str(python),'-m','pkabench.fv_labels','predict',str(temporary/'request.json'),str(temporary/'labels.json')],
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=1800,check=False)
                if result.returncode:raise RuntimeError(result.stdout[-4000:])
                labels=read(temporary/'labels.json')
                # Match v1: record method/state errors rather than inventing
                # labels or changing unsupported chemistry. The state can be
                # quarantined while retaining successful antigen predictions.
                comparisons,coverage=compare(manifest['runtime'],metadata,atoms,labels)
                destination.mkdir(exist_ok=False)
                atomic_json(destination/'sites.json',sites);atomic_json(destination/'labels.json',labels)
                archive(destination/'teacher-inputs.tar.gz',dict(**{s+'.pdb':text for s,text in texts.items()},
                    **{'mapping.json':json.dumps(mappings),'comparison.json':json.dumps(dict(rows=comparisons,coverage=coverage))}))
            site_keys={(s['chain'],s['resnum'],s['icode'],s['group']) for s in sites}
            for method in MODELS:
                for state,rows in labels[method].items():
                    keys=[tuple(r[:4]) for r in rows]
                    if len(set(keys))!=len(keys) or not set(keys)<=site_keys:raise ValueError('label key absent or duplicated')
                    if any(SIDES[r[0]]!=state for r in rows) and state!='AB':raise ValueError('label on wrong side')
            status='partial_teacher_quarantine' if labels['errors'] else 'labelled_masks_pending'
            meta=dict(format=VERSION,id=rid,status=status,source_structure=str(source/'AB.cif.gz'),
                source_structure_sha256=row['cif_sha256'],source_metadata_sha256=row['structure_sha256'],
                label_manifest_sha256=digest(output/'manifest.json'),source_record_ids=row['source_record_ids'],splits=row['splits'],
                states={'AB':['H','L','G'],'A':['H','L'],'B':['G']},partner_is_side=SIDES,
                teacher_errors=labels['errors'],state_status=labels['state_status'],
                real_termini=[list(k) for k in sorted(real)],counts=dict(sites=len(sites),
                    incomplete_functional_sites=sum(not s['functional_atoms_complete'] for s in sites),
                    labels={m:{st:len(rows) for st,rows in labels[m].items()} for m in MODELS}),
                teacher_input_sha256={s:hashlib.sha256(t.encode()).hexdigest() for s,t in texts.items()},
                outputs={name:digest(destination/name) for name in ['sites.json','labels.json','teacher-inputs.tar.gz']},
                elapsed_s=time.monotonic()-started,slurm_job=os.environ['SLURM_JOB_ID'],no_gpu=True,
                training_enabled=False)
            atomic_json(destination/'meta.json',meta);results.append(dict(id=rid,status=status,elapsed_s=meta['elapsed_s']))
            print(json.dumps(results[-1]),flush=True)
        except Exception as exc:
            import traceback
            failures.append(dict(id=rid,error=str(exc),traceback=traceback.format_exc()))
            print(json.dumps(failures[-1]),flush=True)
    atomic_json(output/'build'/('explicit-ids.json' if ids else 'pilot.json' if pilot else f'worker-{index}.json'),dict(results=results,failures=failures))
    if failures:raise RuntimeError(f'{len(failures)} label failures')


def summarize(output, pilot=False):
    require_compute();output=Path(output);manifest=read(output/'manifest.json')
    entries=[r for r in manifest['entries'] if not pilot or r['id'] in manifest['pilot_ids']]
    all_rows=[];coverage=[];counts=Counter();label_counts=Counter();total_time=0.;quarantine=[]
    for row in entries:
        folder=output/'entries'/row['id'];meta=read(folder/'meta.json')
        if meta['label_manifest_sha256']!=digest(output/'manifest.json'):raise ValueError('manifest mismatch')
        for name,sha in meta['outputs'].items():checked(folder/name,sha)
        sites=read(folder/'sites.json');labels=read(folder/'labels.json')
        if labels['errors']:quarantine.append(dict(id=row['id'],errors=labels['errors']))
        if any(s['train_mask'] or s['eval_mask'] or s['partner']!=SIDES[s['chain']] for s in sites):raise ValueError('side/mask contract')
        with tarfile.open(folder/'teacher-inputs.tar.gz','r:gz') as tar:
            comparison=json.load(tar.extractfile('comparison.json'))
            for state,sha in meta['teacher_input_sha256'].items():
                raw=tar.extractfile(state+'.pdb').read()
                if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('teacher input hash')
        all_rows.extend(comparison['rows']);coverage.extend(comparison['coverage'])
        counts.update(dict(entries=1,source_records=len(row['source_record_ids']),sites=len(sites),
            complete_entries=int(not labels['errors']),partial_teacher_entries=int(bool(labels['errors'])),
            empty_free_antigen=int(labels['state_status']['B']=='empty_no_supported_sites'),
            incomplete_functional_sites=meta['counts']['incomplete_functional_sites']))
        for m in MODELS:
            for state,rs in labels[m].items():label_counts[m+'_'+state]+=len(rs)
        total_time+=meta['elapsed_s']
    # Recheck every frozen original input, including membership/source files
    # recorded by step 1. These reads never modify the old releases.
    for path,sha in manifest['input_pins'].items():checked(path,sha)
    for path,sha in manifest['code_pins'].items():checked(path,sha)
    import numpy as np
    strata={}
    for method in MODELS:
        for state in ['AB','B']:
            rows=[r for r in all_rows if r['method']==method and r['state']==state]
            for name,select in {
                'all':lambda r:True,
                'identical_antigen':lambda r:r['antigen_geometry_identical'],
                'far_from_L_HAg_identical_pair':lambda r:r['source_ab_family']=='H' and r['pair_geometry_identical'] and r['far_from_L'],
                'far_from_added_identical_pair':lambda r:r['pair_geometry_identical'] and r['far_from_added_chain'],
            }.items():
                selected=[r for r in rows if select(r)];v=np.array([r['abs_difference'] for r in selected])
                strata[method+'_'+state+'_'+name]=dict(sites=len(v),sources=len({r['source_id'] for r in selected}),
                    exact=int(np.sum(v<1e-8)),within_0_01=int(np.sum(v<=.01000001)),
                    mae=float(v.mean()) if len(v) else None,p95=float(np.percentile(v,95)) if len(v) else None,
                    max=float(v.max()) if len(v) else None,
                    worst=sorted(selected,key=lambda r:-r['abs_difference'])[:10])
    summary=dict(format=VERSION,stage=2,status='pilot_complete' if pilot else 'label_build_complete',
        counts=dict(counts),label_counts=dict(label_counts),strata=strata,
        teacher_quarantine=quarantine,
        coverage=dict(matched=sum(r['matched'] for r in coverage),missing_new=sum(r['missing_new'] for r in coverage),
            unmapped=sum(r['unmapped'] for r in coverage),details=coverage),
        inputs_unchanged=True,training_enabled=False,steps_3_4_started=False,no_gpu=True,
        serial_elapsed_s=total_time,manifest_sha256=digest(output/'manifest.json'))
    atomic_json(output/('pilot-summary.json' if pilot else 'summary.json'),summary)
    # One compressed row table, no new per-site or per-state loose files.
    path=output/('pilot-comparison.json.gz' if pilot else 'comparison.json.gz')
    with path.open('xb') as stream:
        with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as gz:gz.write(json.dumps(all_rows,separators=(',',':')).encode())
    print(json.dumps(dict(counts=dict(counts),label_counts=dict(label_counts),strata={k:{x:v[x] for x in ['sites','exact','mae','p95','max']} for k,v in strata.items()})),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('register');p.add_argument('--runtime',required=True);p.add_argument('--structures',required=True);p.add_argument('--output',required=True);p.add_argument('--shards',type=int,default=16)
    p=sub.add_parser('work');p.add_argument('--output',required=True);p.add_argument('--index',type=int);p.add_argument('--pilot',action='store_true');p.add_argument('--ids',nargs='+')
    p=sub.add_parser('summarize');p.add_argument('--output',required=True);p.add_argument('--pilot',action='store_true')
    p=sub.add_parser('predict');p.add_argument('request');p.add_argument('destination')
    args=parser.parse_args()
    if args.action=='register':register(args.runtime,args.structures,args.output,args.shards)
    elif args.action=='work':work(args.output,args.index,args.pilot,args.ids)
    elif args.action=='summarize':summarize(args.output,args.pilot)
    else:predict(args.request,args.destination)


if __name__=='__main__':main()
