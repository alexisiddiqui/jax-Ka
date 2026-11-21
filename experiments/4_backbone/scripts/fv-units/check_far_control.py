"""Replay the single 0.01-pKa distant-site discrepancy against frozen v1.

Inputs: pinder-pkai-fv-v1/labels-v3 and pinder-pkai-v1, both read-only.
Compares newly exported old/free-antigen and new/free-antigen features and
unrounded pKAI outputs using the original isolated CPU environment.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import struct
import sys
import tarfile

from pkabench.runtime import atomic_json,require_compute


def worker(request):
    require_compute()
    from importlib.util import find_spec
    import torch
    sys.path.insert(0,str(Path(find_spec('pkai').origin).parent))
    from protein import Protein,PK_MODS
    from pKAI import load_model
    torch.set_num_threads(1);data=json.loads(Path(request).read_text());results={}
    for name,item in data['inputs'].items():
        mapping=item['mapping'];forward={(c,n):(oc,on,oi) for c,n,oc,on,oi in mapping['residues']}
        assigned={(c,n):(kind,oc,on) for c,n,kind,oc,on in mapping['termini']}
        protein=Protein(item['pdb']);protein.apply_cutoff();residues=list(protein.iter_residues(titrable_only=True));idx=None
        for i,r in enumerate(residues):
            if (r.chain,r.resnumb) in assigned:
                kind,c,n=assigned[r.chain,r.resnumb];key=(*forward[c,n],'NTERM' if kind=='NTR' else 'CTERM')
            else:key=(*forward[r.chain,r.resnumb],r.resname)
            if list(key)==item['target']:idx=i
        if idx is None:raise ValueError('control site not found')
        x=torch.stack([r.input_layer for r in residues]);model=load_model('pKAI','cpu')
        with torch.no_grad():raw=float(model(x).reshape(-1)[idx])+PK_MODS[residues[idx].resname]
        with contextlib.redirect_stdout(io.StringIO()):public=protein.predict_pkas(model,'cpu')[idx][-1]
        features=struct.pack('<'+str(x.shape[1])+'f',*x[idx].tolist())
        results[name]=dict(feature_sha256=hashlib.sha256(features).hexdigest(),
            unrounded_pka=raw,public_pka=public,sites=len(residues),site_index=idx)
    atomic_json(data['output'],dict(results=results,features_identical=results['old']['feature_sha256']==results['new']['feature_sha256'],
        replay_public_equal=results['old']['public_pka']==results['new']['public_pka'],stored_old_pka=data['stored_old_pka'],
        stored_new_pka=data['stored_new_pka']))


def prepare(labels):
    require_compute()
    from pkabench.fv_labels import read,read_atoms,old_entry
    from pkabench.prep import export_pdb
    from pkabench.pkai_termini import add_termini
    labels=Path(labels);manifest=read(labels/'manifest.json');summary=read(labels/'summary.json')
    worst=summary['strata']['pkai_B_identical_antigen']['worst'][0]
    output=labels/'build/rounding-control';output.mkdir(exist_ok=False)
    source=old_entry(manifest['runtime'],worst['source_id']);state=worst['source_state']
    mapping=export_pdb(read_atoms(source/(state+'.cif.gz')),output/'old.pdb')
    rows=[[c,n,*v] for (c,n),v in mapping.items()]
    if rows!=read(source/('map_'+state+'.json')):raise ValueError('original map no longer reproducible')
    reverse={v:k for k,v in mapping.items()};evidence=read(source/'input_atom_mask.json.gz')
    art={tuple(k) for k in evidence['artificial_terminal_keys']}
    real=[s for s in read(source/'sites.json') if s['partner']==state and s['group'] in ['NTERM','CTERM'] and (s['chain'],s['resnum'],s['icode']) not in art]
    nt=[reverse[s['chain'],s['resnum'],s['icode']] for s in real if s['group']=='NTERM']
    ct=[reverse[s['chain'],s['resnum'],s['icode']] for s in real if s['group']=='CTERM']
    text,assigned=add_termini((output/'old.pdb').read_text(),nt,ct);(output/'old.pdb').write_text(text)
    oldmap=dict(residues=rows,termini=[[c,n,kind,oc,on] for (c,n),(kind,oc,on) in assigned.items()])
    with tarfile.open(labels/'entries'/worst['id']/'teacher-inputs.tar.gz') as tar:
        (output/'new.pdb').write_bytes(tar.extractfile('B.pdb').read())
        newmap=json.load(tar.extractfile('mapping.json'))['B']
    request=dict(output=str(output/'result.json'),stored_old_pka=worst['old_pka'],stored_new_pka=worst['new_pka'],inputs={
        'old':dict(pdb=str(output/'old.pdb'),mapping=oldmap,target=worst['source_key']),
        'new':dict(pdb=str(output/'new.pdb'),mapping=newmap,target=worst['output_key'])})
    atomic_json(output/'request.json',request)
    python=Path(manifest['runtime'])/'envs/pkai/bin/python'
    subprocess.run([str(python),__file__,'--worker',str(output/'request.json')],check=True)
    print((output/'result.json').read_text(),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='--worker':worker(sys.argv[2])
    else:prepare(sys.argv[1])
