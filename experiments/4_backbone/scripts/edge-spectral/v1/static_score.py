"""Native/decoy static consensus scoring on immutable, packed surface inputs."""
import argparse,json,os,time,zlib
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,require_compute
from static_geometry import run_direction


def read(path):return json.loads(Path(path).read_text())

def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(x) for x in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.floating):return float(value)
    return value


def matched(aa,rsa,seed,dense=False):
    rng=np.random.default_rng(seed);perm=np.arange(len(aa));bins=np.digitize(rsa,[.1,.25,.5,.75] if dense else [.25,.5,.75])
    for a,b in sorted(set(zip(aa.tolist(),bins.tolist()))):
        idx=np.flatnonzero((aa==a)&(bins==b))
        if len(idx)>1:
            order=rng.permutation(idx);perm[order]=np.roll(order,1)
    return perm


def clouds(out,dense_cap=512):
    meta=read(out/'surfaces.json');result={};index={}
    with np.load(out/'surfaces.npz') as arrays:
        for row in meta['units']:
            cid=row['cid'];k=row['key'];role=row['role'];full={name:arrays[f'{k}/{name}'].copy() for name in ['x','n','desc','owner','aa','rsa']}
            index.setdefault(cid,{})[role]=row
            for panel in ['primary','dense']:
                v=arrays[f'{k}/primary_vertex'].copy() if panel=='primary' else arrays[f'{k}/dense_vertex'].copy()
                if panel=='dense' and len(v)>dense_cap:
                    v=np.sort(np.random.default_rng([17,zlib.crc32(row['id'].encode()),dense_cap]).choice(v,dense_cap,replace=False))
                rid=arrays[f'{k}/primary_rid'].copy() if panel=='primary' else full['owner'][v]
                p=matched(full['aa'][rid],full['rsa'][rid],[17,zlib.crc32(cid.encode()),row['side']],panel=='dense')
                data=dict(x=full['x'][v],n=full['n'][v],desc=full['desc'][v],vertex=v,rid=rid,shuffle=full['desc'][v][p],permutation=p,eval_rid=arrays[f'{k}/primary_rid'].copy())
                result.setdefault(panel,{}).setdefault(cid,{})[role]=data
    return result,index


def proper_rmsd(source,target):
    x=source-source.mean(0);y=target-target.mean(0);u,_,vh=np.linalg.svd(x.T@y);d=np.eye(3);d[2,2]=np.linalg.det(vh.T@u.T);r=vh.T@d@u.T;t=target.mean(0)-r@source.mean(0)
    return float(np.sqrt(np.mean(np.sum(np.square(source@r.T+t-target),axis=1))))


def point_residue_scores(a,b,sa,sb,n):
    value=np.zeros(n)
    np.maximum.at(value,a['rid'],sa);np.maximum.at(value,b['rid'],sb)
    maximum=value.max(initial=0)
    return value/max(maximum,1e-20)


def pair(out,cloud,index,cid,other,panel,k,control,iterations,pose_data=None,roles=('Ab','Ag')):
    a=cloud[panel][cid][roles[0]];b=cloud[panel][other][roles[1]];seed=[20261125,zlib.crc32((cid+'|'+roles[0]+'|'+other+'|'+roles[1]).encode()),k]
    t=time.perf_counter();forward,fp=run_direction(a,b,k,read(out/'training-scale.json')['s_d'],control,seed,iterations)
    reverse,rp=run_direction(b,a,k,read(out/'training-scale.json')['s_d'],control,seed+[1],iterations)
    scores={'spectral_eigen':(forward['spectral']['eigenvalue']+reverse['spectral']['eigenvalue'])/2,
            'spectral_affinity':(forward['spectral']['affinity_sum']+reverse['spectral']['affinity_sum'])/2}
    for radius in [1.,1.5,2.]:
        scores[f'ransac_{radius}_count']=(forward['ransac'][radius]['count']+reverse['ransac'][radius]['count'])/2
        scores[f'ransac_{radius}_weighted']=(forward['ransac'][radius]['weighted']+reverse['ransac'][radius]['weighted'])/2
    record=dict(id=cid,other=other,roles=list(roles),panel=panel,k=k,control=control,scores=scores,seconds=time.perf_counter()-t,
        timing={key:forward['seconds'][key]+reverse['seconds'][key] for key in forward['seconds']},
        eigen_residual=max(forward['spectral']['eigen_residual'],reverse['spectral']['eigen_residual']),
        valid_hypotheses=[forward['fitted_hypotheses'],reverse['fitted_hypotheses']],points=[len(a['x']),len(b['x'])])
    if cid==other and roles==('Ab','Ag') and pose_data is not None:
        n=pose_data[cid]['n'];record['interface']={};record['pose']={};record['native_candidate_fraction']=[forward['native_candidate_fraction'],reverse['native_candidate_fraction']]
        sa=(fp['spectral'][0]+rp['spectral'][1])/2;sb=(fp['spectral'][1]+rp['spectral'][0])/2
        record['interface']['spectral']=point_residue_scores(a,b,sa,sb,n)
        for radius in [1.,1.5,2.]:
            sa=(fp['ransac'][radius][0]+rp['ransac'][radius][1])/2;sb=(fp['ransac'][radius][1]+rp['ransac'][radius][0])/2
            record['interface'][f'ransac_{radius}']=point_residue_scores(a,b,sa,sb,n)
            f=forward['ransac'][radius];r=reverse['ransac'][radius];which=r if r['count']>f['count'] else f;rotation=which['rotation'];translation=which['translation']
            if rotation is None:record['pose'][str(radius)]=dict(interface_RMSD=None,target_fixed_RMSD=None,within5=False);continue
            if which is r:rotation=rotation.T;translation=-rotation@translation
            ab=pose_data[cid]['ab_CA'];ag=pose_data[cid]['ag_CA'];moved=ab@rotation.T+translation
            fixed=float(np.sqrt(np.mean(np.sum(np.square(moved-ab),axis=1))))
            rmsd=proper_rmsd(np.concatenate([moved,ag]),np.concatenate([ab,ag]));record['pose'][str(radius)]=dict(interface_RMSD=rmsd,target_fixed_RMSD=fixed,within5=rmsd<5,rotation=rotation,translation=translation)
    return record


def pilot(out):
    cloud,index=clouds(out);ids=sorted(index);i=len(ids)//2;cid=ids[i];pairs=[(cid,cid),(cid,ids[(i+1)%len(ids)])];result=[]
    for a,b in pairs:
        for panel in ['primary','dense']:
            for k in [5,10]:
                for control in ['real','shuffle','geometry']:
                    record=pair(out,cloud,index,a,b,panel,k,control,4096);result.append(record)
                    print(json.dumps(dict(id=a,other=b,panel=panel,k=k,control=control,seconds=record['seconds'],points=record['points'],timing=record['timing'])),flush=True)
    atomic_json(out/'pilot.json',clean(dict(records=result,iterations=4096)))


def worker(out,panel,task,tasks,dense_cap):
    cloud,index=clouds(out,dense_cap);plan=read(out/'gate-plan.json');pose={cid:{k:np.asarray(v) if k.endswith('_CA') else v for k,v in r.items()} for cid,r in plan['pose'].items()}
    selected=plan['pairs'][task::tasks];records=[];began=time.perf_counter();cpu=time.process_time()
    for count,(cid,role,other,orole) in enumerate(selected,1):
        for k in [5,10]:
            for control in ['real','shuffle','geometry']:records.append(pair(out,cloud,index,cid,other,panel,k,control,4096,pose,roles=(role,orole)))
        if count%8==0:print(json.dumps(dict(panel=panel,task=task,done=count,total=len(selected),seconds=time.perf_counter()-began)),flush=True)
    dest=out/'scores';dest.mkdir(exist_ok=True)
    atomic_json(dest/f'{panel}-{task:03d}.json',clean(dict(records=records,panel=panel,task=task,tasks=tasks,pairs=len(selected),dense_cap=dense_cap,wall_seconds=time.perf_counter()-began,cpu_seconds=time.process_time()-cpu,iterations=4096)))
    print(json.dumps(dict(complete=True,panel=panel,task=task,pairs=len(selected),seconds=time.perf_counter()-began)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['pilot','worker']);p.add_argument('--out',required=True);p.add_argument('--panel',choices=['primary','dense'],default='primary');p.add_argument('--task',type=int,default=0);p.add_argument('--tasks',type=int,default=32);p.add_argument('--dense-cap',type=int,default=256);a=p.parse_args()
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    if a.phase=='pilot':pilot(Path(a.out))
    else:worker(Path(a.out),a.panel,a.task,a.tasks,a.dense_cap)
