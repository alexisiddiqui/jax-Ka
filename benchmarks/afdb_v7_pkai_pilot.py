"""Bounded all-atom AF-view pKAI/pKAI+ pilot. Never activates training."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pkabench.afdb_labels import reconstruct,atom_array,assembly_chains,missing_heavy,export_teacher,remove_internal_donor_oxt
from pkabench.prep import complete
from pkabench.runtime import atomic_json,digest,require_compute
from pkatrain.afdb_native import load_native,atom_sha256
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter

CONFIG=None;VIEWS={};MODELS=[];PREPARED=None


def read(path):return json.loads(Path(path).read_text())


def init(config,cpus):
    global CONFIG,VIEWS,MODELS,PREPARED
    import multiprocessing
    identity=multiprocessing.current_process()._identity
    os.sched_setaffinity(0,{cpus[((identity[-1] if identity else 1)-1)%len(cpus)]})
    CONFIG=config;root=Path(config['release'])
    VIEWS={s:AugmentationStore(root/'views'/s) for s in ['pinder','pkpdb','sabdab']}
    for kind in ['cached','new']:
        for path in read(root/'models'/f'{kind}-catalogue.json')['paths']:MODELS.append(AugmentationStore(path))
    PREPARED=AugmentationStore(Path(config['audit'])/'sabdab/prepared')


def donor_frame(accession):
    for store in reversed(MODELS):
        if accession in store.by_id:return store.raw(accession)
    raise KeyError(accession)


def real_termini(row,native):
    if 'true_termini' in native:
        return {(r['chain'],int(r['number']),r['insertion'],r['group']) for r in native['true_termini']}
    if row['source']=='sabdab':
        return {(r['chain'],int(r['number']),r['insertion'],r['group'])
            for r in PREPARED.raw(row['unit_id'])['metadata']['result']['true_termini']}
    if row['source']=='pinder':
        cifs=[Path(p['path']) for p in row['input_pins'] if Path(p['path']).name=='AB.cif.gz']
        labels=read(cifs[0].parent/'labels.json')
        aliases={'NTR':'NTERM','CTR':'CTERM','NTERM':'NTERM','CTERM':'CTERM'}
        return {(str(c),int(n),str(i),aliases[g]) for c,n,i,g,v in labels['pkai']['AB'] if g in aliases}
    return {(*key,group) for key,node in zip(native['keys'],native['graph']['nodes'])
        for group,column in [('NTERM',20),('CTERM',21)] if node[column]>.5}


def validate(labels,states):
    if labels.get('errors'):raise ValueError('Teacher errors: '+repr(labels['errors']))
    for method in ['pkai','pkai_plus']:
        if set(labels[method])!=set(states):raise ValueError('Missing assembly predictions')
        for state,rows in labels[method].items():
            keys=[tuple(r[:4]) for r in rows]
            if len(keys)!=len(set(keys)) or any(not np.isfinite(float(r[4])) for r in rows):
                raise ValueError('Duplicate/nonfinite targets')


def outcomes_table(results):
    # Arrow infers top-level columns from the first row. Failures and native
    # controls have different fields, so establish their union explicitly.
    fields=sorted({k for r in results for k in r})
    return pa.Table.from_pylist([{k:r.get(k) for k in fields} for r in results])


def predict(atoms,row,real,work,prefix):
    states=assembly_chains(row);mappings={};arrays={};preparation={}
    directory=work/prefix;directory.mkdir()
    for state,chains in states.items():
        part=atoms[np.isin(atoms.chain_id,chains)];before=atom_sha256(part);missing=missing_heavy(part)
        scope={tuple(k[:3]):k[3] for k in real if k[0] in chains and k[3]=='CTERM'}
        absent_cterm=[list(k) for k in scope if not np.any((part.chain_id==k[0])&(part.res_id==k[1])&(part.ins_code==k[2])&(part.atom_name=='OXT'))]
        started=time.monotonic();rebuilt=False;observed=len(part)
        if missing or absent_cterm:
            sub=directory/state;sub.mkdir()
            part=complete(part,CONFIG['pdb2pqr'],sub);rebuilt=True
        if missing_heavy(part):raise ValueError('Heavy-atom preparation incomplete')
        for c,n,i in scope:
            if not np.any((part.chain_id==c)&(part.res_id==n)&(part.ins_code==i)&(part.atom_name=='OXT')):
                raise ValueError('True C terminus lacks OXT after completion')
        path=directory/(state+'.pdb');mappings[state]=export_teacher(part,real,path)
        preparation[state]=dict(raw_atom_sha256=before,prepared_atom_sha256=atom_sha256(part),
            teacher_pdb_sha256=digest(path),completion_needed=rebuilt,missing_heavy=missing,
            missing_true_cterm_OXT=absent_cterm,added_atoms=len(part)-observed,
            completion_s=time.monotonic()-started,observed_coordinates_preserved=True)
        arrays[prefix+'_teacher_pdb_'+state]=np.frombuffer(path.read_bytes(),np.uint8)
    request=dict(states=list(states),mappings=mappings,teacher_input_pins=CONFIG['teacher_input_pins'])
    atomic_json(directory/'request.json',request);started=time.monotonic()
    with (directory/'teacher.log').open('w') as log:
        try:
            subprocess.run([CONFIG['teacher_python'],'-m','pkabench.pkai_native',str(directory/'request.json'),str(directory/'labels.json')],
                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        except subprocess.CalledProcessError as exc:
            raise ValueError((directory/'teacher.log').read_text()[-2500:]) from exc
    labels=read(directory/'labels.json');validate(labels,states)
    return dict(labels=labels,request=request,preparation=preparation,teacher_process_s=time.monotonic()-started),arrays


def one(row):
    started=time.monotonic();result=dict(unit_id=row['unit_id'],source=row['source'],n_res=row['n_res'],
        operational_role=row['operational_role'],training_qualified=False,training_activated=False)
    metadata={};arrays={}
    try:
        native=load_native(row,runtime=CONFIG['runtime'],audit=CONFIG['audit'],native_root=CONFIG['native_root'])
        frame=VIEWS[row['source']].raw(row['unit_id']);residues=reconstruct(row,native,frame,donor_frame)
        result['reconstruction_s']=time.monotonic()-started
        result['mismatched_residues']=int(np.sum(frame['arrays']['residue_source']==2))
        real=real_termini(row,native)
        with tempfile.TemporaryDirectory(prefix='af-pkai-',dir=CONFIG['scratch']) as directory:
            work=Path(directory);atoms=atom_array(residues,native['names'],native['keys'])
            raw_atom_sha256=atom_sha256(atoms)
            atoms,removed=remove_internal_donor_oxt(atoms,native['keys'],frame['arrays']['residue_source'])
            prediction,arrays=predict(atoms,row,real,work,'alternate')
            prediction.update(replayed_atom_sha256=raw_atom_sha256,removed_internal_donor_oxt=removed)
            metadata=dict(alternate=prediction,true_termini=sorted(real),view_frame_sha256=VIEWS[row['source']].by_id[row['unit_id']]['sha256'],
                view_manifest_sha256=digest(Path(CONFIG['release'])/'views'/row['source']/'manifest.json'),
                native_context_sha256=row['native_context_sha256'],membership_sha256=frame['metadata']['membership_sha256'],
                donor_artifacts=frame['metadata']['donor_artifacts'],mapping_receipt_sha256=frame['metadata']['mapping_receipt_sha256'])
            if row.get('native_adapter')=='sabdab-repair-v2':
                metadata.update(native_adapter=row['native_adapter'],native_repair_tier=native['native_repair_tier'],
                    native_query_policy_sha256=native['native_query_policy_sha256'],exclude_rebuilt_site_labels=True)
                arrays['native_default_query_mask']=native['native_default_query_mask'].copy()
            if row['native_control']:
                control,extra=predict(atom_array(native['residues'],native['names'],native['keys']),row,real,work,'native')
                metadata['native_control']=control;arrays.update(extra)
                differences=[]
                for state,values in prediction['labels']['pkai'].items():
                    reference={tuple(r[:4]):r[4] for r in control['labels']['pkai'][state]}
                    differences.extend(float(r[4])-reference[tuple(r[:4])] for r in values if tuple(r[:4]) in reference)
                result['native_control_shared_sites']=len(differences)
                result['native_control_abs_delta_pka_quantiles']=np.quantile(np.abs(differences),[0,.5,.9,1]).tolist() if differences else []
            result.update(status='teacher_predictions_obtained',sites={m:sum(map(len,prediction['labels'][m].values())) for m in ['pkai','pkai_plus']},
                teacher_process_s=prediction['teacher_process_s'],
                completion_s=sum(p['completion_s'] for p in prediction['preparation'].values()),
                added_atoms=sum(p['added_atoms'] for p in prediction['preparation'].values()),removed_donor_oxt=len(removed))
    except Exception as exc:
        result.update(status='withheld_pilot_failure',error=repr(exc),traceback=traceback.format_exc()[-5000:])
    result['wall_s']=time.monotonic()-started;metadata['result']=result
    return result,metadata,arrays


def main(args):
    require_compute(threads=args.workers+1);start=time.monotonic();args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'summary.json').exists():raise FileExistsError('Immutable pilot already exists')
    release=read(args.release/'run.json');teacher=read(args.teacher_config)
    config={k:release[k] for k in ['runtime','audit','native_root']}
    config.update(release=str(args.release),teacher_input_pins=teacher['teacher_input_pins'],
        teacher_python=args.teacher_python,pdb2pqr=args.pdb2pqr,scratch=str(args.output/'scratch'))
    config['teacher_geometry_policy']='stored-receipt-replay+remove-internal-donor-OXT+fixed-observed-heavy-completion-v1'
    Path(config['scratch']).mkdir(exist_ok=True)
    for p,expected in config['teacher_input_pins'].items():
        if digest(p)!=expected:raise ValueError('Changed teacher pin '+p)
    config['pdb2pqr_executable_sha256']=digest(args.pdb2pqr)
    config['script_pins']={str(p):digest(p) for p in [Path(__file__),Path(__file__).parents[1]/'src/pkabench/afdb_labels.py',Path(__file__).parents[1]/'src/pkabench/pkai_native.py']}
    wanted=set();population={};selection=[]
    for source in ['pinder','pkpdb','sabdab']:
        rows=[r for r in pq.read_table(args.release/'views'/source/'outcomes.parquet').to_pylist() if r['status']=='built']
        rows=sorted(rows,key=lambda r:(r['n_res'],r['unit_id']));population[source]=len(rows)
        chosen={rows[int(i)]['unit_id'] for i in np.linspace(.05*(len(rows)-1),.95*(len(rows)-1),args.per_source)}
        wanted.update(chosen);selection.extend(dict(unit_id=r['unit_id'],source=source,n_res=r['n_res']) for r in rows if r['unit_id'] in chosen)
    selected=[]
    for path in sorted((args.release/'inventory').glob('*.parquet')):
        selected.extend(pq.read_table(path,filters=[('unit_id','in',sorted(wanted))]).to_pylist())
    if {r['unit_id'] for r in selected}!=wanted:raise ValueError('Missing pilot inventory')
    selected=sorted(selected,key=lambda r:(r['source'],r['n_res'],r['unit_id']));controlled=set()
    for row in selected:
        row['native_control']=row['source'] not in controlled;controlled.add(row['source'])
    atomic_json(args.output/'inputs.json',dict(config=config,population=population,selection=selection,
        sampling='deterministic size quantiles 5-95%; timing pilot, not random coverage estimate',
        training_qualification_pending=['alternate gap/component environment masks','sidechain completion quality and terminus audit','training-loader label wiring']))
    cpus=sorted(os.sched_getaffinity(0))[1:];results=[]
    provenance=dict(kind='afdb-view-pkai-pilot-v1',inputs_sha256=digest(args.output/'inputs.json'),training_qualified=False)
    with ReleaseWriter(args.output/'records',provenance,zstd_level=1) as writer:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(config,cpus)) as pool:
            for future in as_completed([pool.submit(one,r) for r in selected]):
                result,metadata,arrays=future.result();results.append(result)
                writer.add(result['unit_id'],metadata,arrays,summary=dict(source=result['source'],status=result['status']))
                atomic_json(args.output/'progress.json',dict(done=len(results),expected=len(selected),statuses=dict(Counter(r['status'] for r in results))))
        writer.finish(expected_ids=wanted)
    pq.write_table(outcomes_table(results),args.output/'outcomes.parquet',compression='zstd')
    summary=dict(wall_s=time.monotonic()-start,workers=args.workers,population=population,
        attempted=len(results),statuses=dict(Counter(r['status'] for r in results)),
        training_qualified=False,release_active=False,
        sources={s:dict(attempted=sum(r['source']==s for r in results),
            successful=sum(r['source']==s and r['status']=='teacher_predictions_obtained' for r in results),
            pkai_sites=sum(r.get('sites',{}).get('pkai',0) for r in results if r['source']==s),
            teacher_process_s=[r.get('teacher_process_s') for r in results if r['source']==s],
            preparation_s=[r.get('completion_s') for r in results if r['source']==s]) for s in population})
    atomic_json(args.output/'summary.json',summary);print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--release',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--teacher-config',type=Path,required=True);parser.add_argument('--teacher-python',required=True)
    parser.add_argument('--pdb2pqr',required=True);parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--per-source',type=int,default=8)
    main(parser.parse_args())
