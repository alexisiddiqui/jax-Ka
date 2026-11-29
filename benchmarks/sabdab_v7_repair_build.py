"""Packed repaired SAbDab build and paired deletion/recovery validation (inactive)."""
from __future__ import annotations
import argparse, collections, copy, hashlib, io, json, os, subprocess, sys, tempfile, time, traceback
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pkabench.runtime import require_compute,atomic_json,digest
from pkabench.sabdab_repair import load_frame,positions_numbering,repair,resite,cif_bytes,is_short,atomkey
from pkabench.sabdab_labels import export_states,qualify_labels,source_evidence
from pkatrain.augmentation_store import AugmentationStore,ReleaseWriter,decode
from sabdab_v7_native_scope import atom_signature

H=Path.home();ROOT=H/'_runtime/sabdab-v7-repair-v1';AUDIT=H/'_runtime/sabdab-v7-build-audit-v1'
TEACHER=Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench/envs/pkai/bin/python')


def read(p):return json.loads(Path(p).read_text())


def prepare_input(uid):
    store=AugmentationStore(AUDIT/'sabdab/prepared');frame=store.raw(uid);atoms,md=load_frame(frame)
    if atom_signature(atoms)!=md['structure']['native_coordinate_sha256']:raise ValueError('Native coordinate pin mismatch')
    if md['evidence'] is None:
        from jaxpropka.topology import load_topology
        md['evidence'],_,_,_=source_evidence({},load_topology(atoms,gap_policy='cap',freeze_disulfides=True),md['structure'],source_cif_bytes=frame['arrays']['source_cif'].tobytes())
    atoms,renumber=positions_numbering(atoms,md)
    return store,frame,atoms,md,renumber


def teacher(topology,md,real,directory):
    mappings=export_states(topology,md['structure'],real,directory)
    pins=read(H/'_runtime/sabdab-v7-pkai-build-v1/full/build-inputs.json')['teacher_input_pins']
    atomic_json(directory/'request.json',dict(mappings=mappings,teacher_input_pins=pins))
    run=subprocess.run([str(TEACHER),'-m','pkabench.pkai_native',str(directory/'request.json'),str(directory/'labels.json')],capture_output=True,text=True,timeout=900)
    if run.returncode:raise RuntimeError('pKAI process: '+run.stdout[-1000:]+run.stderr[-2000:])
    labels=read(directory/'labels.json')
    if labels['errors']:raise ValueError('pKAI prediction errors: '+repr(labels['errors']))
    return labels,mappings,{f'teacher_pdb_{s}':np.frombuffer((directory/(s+'.pdb')).read_bytes(),np.uint8) for s in ['AB','A','B']}


def synthetic(atoms,md,spec):
    """Delete observed residues/side chains; exact source sequence supplies identities."""
    from pkabench.prep import missing_atoms
    from jaxpropka.topology import load_topology
    from scipy.spatial import cKDTree
    seed=spec['seed'];rng=np.random.default_rng(seed);out=atoms.copy();original=out.copy()
    keys=list(dict.fromkeys(atomkey(a)[:3] for a in out));bychain=collections.defaultdict(list)
    for k in keys:bychain[k[0]].append(k)
    kind,length=spec['gap_kind'],spec['gap_length'];candidates=[]
    for chain,rr in bychain.items():
        if len(rr)<length+5:continue
        if kind=='internal_gap':
            candidates.extend((chain,rr[i:i+length]) for i in range(2,len(rr)-length-1))
        else:candidates.extend([(chain,rr[:length]),(chain,rr[-length:])])
    if not candidates:raise ValueError('No synthetic deletion placement for requested defect length')
    chain,cut=candidates[int(rng.integers(len(candidates)))];cutset=set(cut)
    # Defect-free input cannot contain a nonconsecutive source interval in the cut.
    if any(b[1]!=a[1]+1 for a,b in zip(cut,cut[1:])):raise ValueError('Synthetic deletion crosses intentional scope omission')
    out=out[np.asarray([atomkey(a)[:3] not in cutset for a in out])]
    bb={'N','CA','C','O','OXT'};selected=[]
    # Target type is balanced over the cohort; choose that type on each side if possible.
    types=['ASP','GLU','HIS','CYS','TYR','LYS','ARG'];target=types[spec['index']%len(types)]
    for side in ['A','B']:
        rr=[k for k in keys if k not in cutset and md['structure']['side_by_chain'][k[0]]==side]
        tit=[k for k in rr if str(original.res_name[np.flatnonzero((original.chain_id==k[0])&(original.res_id==k[1]))[0]]) in types]
        preferred=[k for k in tit if str(original.res_name[np.flatnonzero((original.chain_id==k[0])&(original.res_id==k[1]))[0]])==target]
        if tit:selected.append((preferred or tit)[int(rng.integers(len(preferred or tit)))])
    selected=set(selected)
    out=out[np.asarray([atomkey(a)[:3] not in selected or str(a.atom_name) in bb for a in out])]
    md=copy.deepcopy(md);ev=md['evidence'];ev['defects']=[];top=load_topology(out,gap_policy='cap',freeze_disulfides=True);miss=missing_atoms(top)
    ev['atoms']=[]
    for i,k in enumerate(top.keys):
        key=(k.chain,k.number,k.insertion);ev['atoms'].append(dict(key=list(key),label_seq_id=k.number,missing_atoms=miss.get(i,[])))
        if i in miss:ev['defects'].append(dict(kind='missing_atoms',key=list(key),centres=[top.backbone[i,1].astype(float).tolist()],extent=8.))
    start,end=cut[0][1],cut[-1][1];xyz={atomkey(a):a.coord for a in out}
    centres=[xyz[(chain,p,'','CA')].astype(float).tolist() for p in [start-1,end+1] if (chain,p,'','CA') in xyz]
    ev['defects'].append(dict(kind=kind,chain=chain,start=start,end=end,length=length,centres=centres,extent=8.,scope_note='synthetic observed-residue deletion'))
    return out,md,dict(sidechain_keys=[list(k) for k in sorted(selected)],deleted_residue_keys=[list(k) for k in cut],target_type=target,gap_kind=kind,gap_length=length)


def validate_errors(native_sites,native_labels,repaired_sites,repaired_labels,original,corruption):
    from scipy.spatial import cKDTree
    from pkabench.sabdab_labels import GROUP_ATOMS
    changed={tuple(k) for k in corruption['sidechain_keys']+corruption['deleted_residue_keys']}
    points=original.coord[np.asarray([atomkey(a)[:3] in changed for a in original])];tree=cKDTree(points)
    nr={(s['chain'],s['resnum'],s['icode'],s['group']):s for s in native_sites}
    rr={(s['chain'],s['resnum'],s['icode'],s['group']):s for s in repaired_sites}
    xyz=collections.defaultdict(list)
    for a in original:xyz[atomkey(a)[:3]].append(a)
    rows=[]
    for model in ['pkai','pkai_plus']:
        for state in ['AB','A','B']:
            old={tuple(r[:4]):r[4] for r in native_labels[model][state]};new={tuple(r[:4]):r[4] for r in repaired_labels[model][state]}
            for key in sorted(old.keys()&new.keys()&nr.keys()&rr.keys()):
                s=nr[key];atoms=xyz[key[:3]];functional=[a.coord for a in atoms if str(a.atom_name) in GROUP_ATOMS[key[3]]]
                distance=float(tree.query(functional)[0].min()) if functional else None
                self_site=key[:3] in changed
                if not self_site and (distance is None or distance>15):continue
                rows.append(dict(model=model,state=state,restype=s['restype'],group=key[3],side=s['partner'],
                    category='rebuilt_residue' if self_site else 'neighbour_15A',interface=s['interface'],
                    source_label_position=key[1],chain=key[0],abs_dpKa=abs(new[key]-old[key]),signed_dpKa=new[key]-old[key],
                    neighbour_distance_A=distance,synthetic_provenance=rr[key]['provenance']))
    individual=list(rows)
    bykey={(r['model'],r['state'],r['chain'],r['source_label_position'],r['group']):r for r in individual}
    for r in individual:
        if r['state']!='AB':continue
        free=bykey.get((r['model'],r['side'],r['chain'],r['source_label_position'],r['group']))
        if free:
            delta=r['signed_dpKa']-free['signed_dpKa']
            rows.append(dict(r,state='delta_AB_own_free',signed_dpKa=delta,abs_dpKa=abs(delta)))
    return rows


def one(spec,destination,validation=False):
    uid=spec['unit_id'];started=time.monotonic();result=dict(unit_id=uid,release_active=False,stage='input')
    try:
        store,frame,atoms,md,renumber=prepare_input(uid);result.update(operational_role=md['result']['operational_role'],original_n_res=md['result']['n_res'])
        original=atoms.copy();original_md=copy.deepcopy(md);native_sites=None;native_labels=None;corruption=None
        if validation:
            result['stage']='native_validation_teacher'
            native_prov=[dict(chain=k[0],number=k[1],insertion=k[2],provenance='native',added_atoms=[]) for k in dict.fromkeys(atomkey(a)[:3] for a in atoms)]
            nt,ns,_,real,_=resite(atoms,md,native_prov)
            with tempfile.TemporaryDirectory(prefix='sab-repair-native-') as tmp:
                native_labels,_,_=teacher(nt,md,real,Path(tmp));native_sites=ns
            atoms,md,corruption=synthetic(atoms,md,spec)
        repair_needed=any(d['kind']=='missing_atoms' or is_short(d) for d in md['evidence']['defects'])
        result['stage']='repair'
        if repair_needed:
            repaired,qc,prov=repair(atoms,md,seed=17)
        else:
            repaired=atoms;qc=dict(observed_heavy_rmsd_A=0.,new_heavy_atoms=0,filled_gaps=[],unchanged=True)
            prov=[dict(chain=k[0],number=k[1],insertion=k[2],provenance='native',added_atoms=[]) for k in dict.fromkeys(atomkey(a)[:3] for a in atoms)]
        result['qc']=qc;result['stage']='sites'
        top,sites,evidence,real,known=resite(repaired,md,prov)
        # Conservatively retain original long-gap exclusions, including numerical boundary sites.
        old_sites={(s['chain'],renumber[(s['chain'],s['resnum'],s['icode'])],'',s['group']):s for s in original_md['sites']}
        for s in sites:
            old=old_sites.get((s['chain'],s['resnum'],s['icode'],s['group']))
            if old and old['gap_rule'] in ('near_long_gap','untested_long_gap'):
                s['train_mask']=False;s['eval_mask']=False;s['gap_rule']=old['gap_rule']
        result['stage']='teacher'
        with tempfile.TemporaryDirectory(prefix='sab-repair-label-') as tmp:
            labels,mappings,arrays=teacher(top,md,real,Path(tmp))
        counts=qualify_labels(sites,labels);mask='train_mask' if result['operational_role']=='train' else 'eval_mask'
        coordinate_hash=atom_signature(repaired)
        result.update(status='over_model_capacity' if top.n_residues>1536 else 'qualified' if counts.get(mask+'_interface',0) else 'no_qualified_interface',
            counts=counts,n_res=top.n_residues,repair_needed=repair_needed,repaired_coordinate_sha256=coordinate_hash,
            prepared_native_frame_sha256=store.by_id[uid]['sha256'],native_component=md['structure']['native_component'],
            validation=validation,wall_s=time.monotonic()-started)
        if validation:
            result['corruption']=corruption
            result['validation_errors']=validate_errors(native_sites,native_labels,sites,labels,original,corruption)
        arrays.update(canonical_cif=np.frombuffer(cif_bytes(repaired),np.uint8),side=np.asarray([0 if md['structure']['side_by_chain'][k.chain]=='A' else 1 for k in top.keys],np.int8))
        structure=copy.deepcopy(md['structure']);structure.update(native_coordinate_sha256=coordinate_hash,
            preparation_sha256=hashlib.sha256(cif_bytes(repaired)).hexdigest(),repair_policy='sabdab-v7-repair-v1',
            n_res=top.n_residues,n_atoms=len(repaired),atoms_added=repair_needed)
        from jaxpropka.parameters import THREE,ALPHABET
        aa=dict(zip(THREE,ALPHABET))
        for chain in structure['chains']:
            chain['observed_sequence']=''.join(aa[str(top.residue(i).res_name[0])] for i,k in enumerate(top.keys) if k.chain==chain['chain'])
        source_map={(r['chain'],r['source_label_position']):r for r in structure['residue_map']}
        structure['residue_map']=[]
        for k in top.keys:
            r=copy.deepcopy(source_map.get((k.chain,k.number),dict(chain=k.chain,source_label_position=k.number,side=structure['side_by_chain'][k.chain])))
            r.update(number=k.number,insertion=k.insertion);structure['residue_map'].append(r)
        metadata=dict(result=result,structure=structure,sites=sites,labels=labels,evidence=evidence,residue_provenance=prov,
            true_termini=[dict(chain=c,number=n,insertion=i,group=g) for c,n,i,g in sorted(real)],
            known_termini=[dict(chain=c,number=n,insertion=i,group=g) for c,n,i,g in sorted(known)],
            request=dict(mappings=mappings),label_structure_sha256=coordinate_hash,
            original_native_coordinate_sha256=md['structure']['native_coordinate_sha256'])
        from pkatrain.augmentation_store import encode
        blob,raw=encode(dict(metadata,parent=uid),arrays,zstd_level=1)
        Path(destination).write_bytes(blob);atomic_json(str(destination)+'.json',dict(result=result,raw_bytes=raw))
    except Exception as exc:
        if hasattr(exc,'qc'):result['qc']=exc.qc
        result.update(status='failed',error=repr(exc),traceback=traceback.format_exc()[-5000:],wall_s=time.monotonic()-started)
        atomic_json(str(destination)+'.json',dict(result=result))


def run(args):
    require_compute(threads=args.workers*2+1)
    from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
    if args.validation:specs=read(ROOT/'validation-plan.json')['specs']
    else:
        store=AugmentationStore(AUDIT/'sabdab/prepared');specs=[dict(unit_id=r['id']) for r in store.rows]
    specs=sorted(specs,key=lambda r:r['unit_id'])[args.shard::args.shards]
    if args.limit:specs=specs[:args.limit]
    out=ROOT/args.output/f'{args.shard:03d}';out.mkdir(parents=True,exist_ok=True)
    provenance=dict(policy='sabdab-v7-repair-v1',validation=args.validation,shard=args.shard,shards=args.shards,
        code_sha256={str(p):digest(p) for p in [Path(__file__),H/'jax-Ka-sabdab-repair/src/pkabench/sabdab_repair.py']},
        selection=specs,release_active=False)
    cpus=sorted(os.sched_getaffinity(0))
    def worker(spec,index,tmp):
        dest=Path(tmp)/(hashlib.sha256(spec['unit_id'].encode()).hexdigest()[:20]+'.bin')
        env=dict(os.environ,OPENMM_CPU_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        cmd=['taskset','-c',','.join(str(c) for c in cpus[1+2*index:3+2*index]),sys.executable,str(Path(__file__)),'--one',json.dumps(spec),'--destination',str(dest)]
        if args.validation:cmd+=['--validation']
        try:
            r=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=1800)
            if not Path(str(dest)+'.json').exists():raise RuntimeError('Repair process exited '+str(r.returncode)+': '+r.stderr[-3000:])
            summary=read(str(dest)+'.json');return summary,dest
        except Exception as e:return dict(result=dict(unit_id=spec['unit_id'],status='failed',stage='isolated_process',error=repr(e))),dest
    with ReleaseWriter(out,provenance,zstd_level=1) as writer,tempfile.TemporaryDirectory(prefix='sab-repair-worker-') as tmp,ThreadPoolExecutor(args.workers) as pool:
        results=[r['summary'] for r in writer.rows];todo=iter([s for s in specs if s['unit_id'] not in writer.ids]);pending={}
        for i in range(args.workers):
            s=next(todo,None)
            if s:pending[pool.submit(worker,s,i,tmp)]=i
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in done:
                index=pending.pop(f);summary,dest=f.result();r=summary['result'];uid=r['unit_id'];results.append(r)
                if r['status']=='failed':writer.add(uid,dict(result=r),{},summary=r)
                else:
                    payload=decode(dest.read_bytes(),max_output_size=summary['raw_bytes'])
                    writer.add(uid,payload['metadata'],payload['arrays'],summary={k:v for k,v in r.items() if k!='validation_errors'})
                dest.unlink(missing_ok=True);Path(str(dest)+'.json').unlink(missing_ok=True)
                atomic_json(out/'progress.json',dict(done=len(results),total=len(specs),statuses=dict(collections.Counter(r['status'] for r in results))))
                print(json.dumps(dict(unit_id=uid,status=r['status'],stage=r['stage'],wall_s=r.get('wall_s'),error=r.get('error'))),flush=True)
                s=next(todo,None)
                if s:pending[pool.submit(worker,s,index,tmp)]=index
        writer.finish(expected_ids=[s['unit_id'] for s in specs])
    atomic_json(out/'summary.json',dict(results=results,release_active=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--one');p.add_argument('--destination');p.add_argument('--validation',action='store_true')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--limit',type=int);p.add_argument('--output',default='pilot')
    args=p.parse_args()
    if args.one:one(json.loads(args.one),args.destination,args.validation)
    else:run(args)
