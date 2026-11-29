"""Independent readback of step-2 pKAI states; no labels, masks or pools built.

Inputs: immutable pinder-pkai-fv-v1/entries plus its new labels-v1 release.
Reconstruct every original atom identity from archived PDB maps, including
the NTR/CTR splits, before comparing with the step-1 mmCIF coordinates.
"""
import argparse
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from pkabench.runtime import atomic_json,digest,require_compute
from pkabench.fv_labels import MODELS,SIDES,checked,read,read_atoms


def replay_state(raw, mapping, source, state):
    from biotite.structure.io.pdb import PDBFile
    teacher=PDBFile.read(io.StringIO(raw.decode())).get_structure(model=1)
    forward={(c,int(n)):(oc,int(on),oi) for c,n,oc,on,oi in mapping['residues']}
    termini={(c,int(n)):(oc,int(on)) for c,n,kind,oc,on in mapping['termini']}
    actual={}
    for atom in teacher:
        key=(str(atom.chain_id),int(atom.res_id));key=termini.get(key,key)
        original=forward[key];identity=(*original,str(atom.atom_name))
        if identity in actual:raise ValueError('duplicate teacher atom identity')
        actual[identity]=np.asarray(atom.coord,float)
    expected={}
    for atom in source:
        if state!='AB' and SIDES[str(atom.chain_id)]!=state:continue
        identity=(str(atom.chain_id),int(atom.res_id),str(atom.ins_code).strip(),str(atom.atom_name))
        expected[identity]=np.asarray(atom.coord,float)
    if actual.keys()!=expected.keys():raise ValueError('teacher state added or dropped atoms')
    delta=np.asarray([actual[k]-expected[k] for k in actual])
    # Only canonical PDB interchange rounding is allowed, no structural repair.
    if float(np.abs(delta).max())>.00055:raise ValueError('teacher input moved source atoms')
    return dict(atoms=len(actual),chains=sorted({k[0] for k in actual}),
        max_coordinate_difference_A=float(np.abs(delta).max()),
        max_atom_displacement_A=float(np.linalg.norm(delta,axis=1).max()))


def verify(output):
    require_compute();output=Path(output);manifest=read(output/'manifest.json');summary=read(output/'summary.json')
    if summary['counts']['entries']!=len(manifest['entries']):raise ValueError('incomplete label release')
    results=[];max_displacement=0.;labels_total=0;quarantined=[]
    for row in manifest['entries']:
        folder=output/'entries'/row['id'];meta=read(folder/'meta.json')
        if meta['label_manifest_sha256']!=digest(output/'manifest.json'):raise ValueError('manifest mismatch')
        for name,sha in meta['outputs'].items():checked(folder/name,sha)
        source=read_atoms(meta['source_structure']);labels=read(folder/'labels.json');sites=read(folder/'sites.json')
        keys={(s['chain'],s['resnum'],s['icode'],s['group']) for s in sites}
        if len(keys)!=len(sites):raise ValueError('duplicate site identities')
        for site in sites:
            if site['partner']!=SIDES[site['chain']]:raise ValueError('partner is a chain rather than side')
            if site['train_mask'] or site['eval_mask']:raise ValueError('training prematurely enabled')
        for model in MODELS:
            states={state:{tuple(r[:4]) for r in rs} for state,rs in labels[model].items()}
            failed={st for m,st,error in labels['errors'] if m==model}
            if states['A'] & states['B'] or (not failed and states['A']|states['B']!=states['AB']):
                raise ValueError('bound/free site inventory differs')
            if not set().union(*states.values())<=keys:raise ValueError('unmapped predicted site')
            for state,rs in labels[model].items():
                if len(rs)!=len(states[state]):raise ValueError('duplicate predicted site')
                for r in rs:
                    if state!='AB' and SIDES[r[0]]!=state:raise ValueError('wrong teacher state')
                    if not np.isfinite(r[4]):raise ValueError('nonfinite label')
                labels_total+=len(rs)
        if labels['errors']:quarantined.append(dict(id=row['id'],errors=labels['errors']))
        with tarfile.open(folder/'teacher-inputs.tar.gz','r:gz') as tar:
            mappings=json.load(tar.extractfile('mapping.json'));states={}
            for state in ['AB','A','B']:
                states[state]=replay_state(tar.extractfile(state+'.pdb').read(),mappings[state],source,state)
        if states['A']['chains']!=['H','L'] or states['B']['chains']!=['G']:
            raise ValueError('free Fv/antigen has wrong chains')
        max_displacement=max(max_displacement,max(s['max_atom_displacement_A'] for s in states.values()))
        results.append(dict(id=row['id'],status='passed',states=states))
    for path,sha in manifest['input_pins'].items():checked(path,sha)
    controls={}
    for model in MODELS:
        for key in [model+'_B_identical_antigen',model+'_AB_far_from_added_identical_pair',
                model+'_AB_far_from_L_HAg_identical_pair']:
            result=summary['strata'][key]
            controls[key]={k:result[k] for k in ['sites','sources','exact','within_0_01','mae','p95','max']}
    mismatches={k:v for k,v in controls.items() if v['sites'] and v['within_0_01']!=v['sites']}
    status='passed_with_teacher_quarantine' if quarantined else 'passed'
    report=dict(status=status if not mismatches else 'controls_need_review',stage=2,
        entries=len(results),labels=labels_total,controls=controls,control_mismatches=mismatches,
        teacher_quarantine=quarantined,complete_entries=len(results)-len(quarantined),
        max_teacher_PDB_atom_displacement_A=max_displacement,source_inputs_unchanged=True,
        no_gpu=True,training_enabled=False,steps_3_4_started=False,results=results,
        label_manifest_sha256=digest(output/'manifest.json'),summary_sha256=digest(output/'summary.json'),
        verification_code_sha256=digest(Path(__file__)))
    atomic_json(output/'verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)
    if mismatches:raise ValueError('far/free antigen controls need investigation')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    verify(parser.parse_args().output)
