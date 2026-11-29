"""Amended C1--C5 static benchmark; packed CPU results and fixed configuration sweep."""
import argparse,gzip,json,os,time,zlib
from pathlib import Path
import numpy as np
from pkabench.runtime import require_compute,atomic_json
from static_score import read,clean,clouds,proper_rmsd
from static_spectral import direction


def inputs(out,dense_cap=256):
    cloud,index=clouds(out,dense_cap);head={}
    with np.load(out/'model-inputs.npz') as a:
        for name in ['hidden','out']:head[name]={field:a[f'head/{name}/{field}'].copy() for field in ['w','b']}
        for panel,cases in cloud.items():
            for cid,roles in cases.items():
                for role,data in roles.items():
                    k=index[cid][role]['key'];data['CA']=a[f'{k}/CA'].copy();data['z']=a[f'{k}/z'][data['rid']];data['z_shuffle']=data['z'][data['permutation']]
    return cloud,index,head


def interface(a,b,points1,points2,n):
    value=np.zeros(n)
    for (u,v,w),left,right in [(points1,a,b),(points2,b,a)]:
        np.maximum.at(value,left['rid'][u],w/2);np.maximum.at(value,right['rid'][v],w/2)
    return value/max(value.max(initial=0),1e-20)


def native_pose(pose,data,reverse=False):
    if pose['rotation'] is None:return dict(interface_RMSD=None,within5=False,valid=False,clash=pose['clash'],reflection=pose['reflection'])
    r=pose['rotation'];t=pose['translation'];ab=np.asarray(data['ab_CA']);ag=np.asarray(data['ag_CA']);u,v=(ag,ab) if reverse else (ab,ag)
    moved=u@r.T+t;rmsd=proper_rmsd(np.r_[moved,v],np.r_[u,v]);return dict(interface_RMSD=rmsd,within5=bool(rmsd<5 and pose['valid']),unvalidated_within5=bool(rmsd<5),valid=pose['valid'],clash=pose['clash'],reflection=pose['reflection'],CA_clash_fraction=pose.get('CA_clash_fraction'))


def compress(out,panel,task,result):
    dest=out/'amended-scores';dest.mkdir(exist_ok=True);path=dest/f'{panel}-{task:03d}.json.gz'
    with path.open('xb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as z:z.write(json.dumps(clean(result),separators=(',',':'),allow_nan=False).encode())


def one_pair(out,cloud,head,pk,panel,plan,iterations):
    cid,role,other,orole=pk;a=cloud[panel][cid][role];b=cloud[panel][other][orole];native=cid==other and role=='Ab' and orole=='Ag';allrows=[];timing={};sigma=read(out/'training-scale.json')['s_d']
    for control in ['real','shuffle','geometry']:
        seed=[20261125,zlib.crc32('|'.join(pk).encode())];forward,fp,ft=direction(a,b,head,sigma,control,seed,panel=='primary',iterations)
        reverse,rp,rt=direction(b,a,head,sigma,control,seed+[1],panel=='primary',iterations);timing[control]={k:ft[k]+rt[k] for k in ft}
        for name,family in forward.items():
            for label,passes in family['spectral'].items():
                for pass_id,first in enumerate(passes):
                    second=reverse[name]['spectral'][label][pass_id];points1=fp[name]['spectral'][label][pass_id];points2=rp[name]['spectral'][label][pass_id]
                    row=dict(pair=pk,panel=panel,control=control,candidate=name,kind='spectral',kernel=label,pass_id=pass_id+1,
                        scores={field:(first[field]+second[field])/2 for field in ['eigenvalue','affinity_sum','validated']},
                        participation=(first['participation']+second['participation'])/2,participation_fraction=(first['participation_fraction']+second['participation_fraction'])/2,
                        candidates=[forward[name]['candidates'],reverse[name]['candidates']],accepted=[first['accepted'],second['accepted']],
                        eigen_residual=max(first['eigen_residual'],second['eigen_residual']),clash_fraction=(first['pose']['clash']+second['pose']['clash'])/2,
                        reflection_fraction=(first['pose']['reflection']+second['pose']['reflection'])/2)
                    if native:
                        row['interface']=interface(a,b,points1,points2,plan['pose'][cid]['n']);chosen=int((second['validated'],second['affinity_sum'])>(first['validated'],first['affinity_sum']))
                        row['pose']=native_pose([first,second][chosen]['pose'],plan['pose'][cid],bool(chosen))
                    allrows.append(row)
            fpasses=family['ransac'];rpasses=reverse[name]['ransac']
            for pass_id in [0,1]:
                for radius in ['1.0','1.5','2.0']:
                    f=fpasses[pass_id][radius] if pass_id<len(fpasses) else None;r=rpasses[pass_id][radius] if pass_id<len(rpasses) else None
                    row=dict(pair=pk,panel=panel,control=control,candidate=name,kind='ransac',kernel='r'+radius,pass_id=pass_id+1,
                        scores={field:((f[field] if f else 0)+(r[field] if r else 0))/2 for field in ['count','weighted','validated_count','validated_weighted']},
                        candidates=[forward[name]['candidates'],reverse[name]['candidates']],clash_fraction=((f['pose']['clash'] if f else False)+(r['pose']['clash'] if r else False))/2,
                        reflection_fraction=((f['pose']['reflection'] if f else False)+(r['pose']['reflection'] if r else False))/2)
                    if native:
                        empty=(np.zeros(0,int),np.zeros(0,int),np.zeros(0));p1=fp[name]['ransac'][pass_id][radius] if pass_id<len(fpasses) else empty;p2=rp[name]['ransac'][pass_id][radius] if pass_id<len(rpasses) else empty
                        row['interface']=interface(a,b,p1,p2,plan['pose'][cid]['n'])
                        chosen=r if r and (not f or (r['validated_count'],r['count'])>(f['validated_count'],f['count'])) else f
                        row['pose']=native_pose(chosen['pose'],plan['pose'][cid],chosen is r) if chosen else dict(interface_RMSD=None,within5=False,valid=False,clash=False,reflection=False)
                    allrows.append(row)
    return allrows,timing


def main(out,phase,panel,task,tasks,dense_cap,iterations):
    cloud,index,head=inputs(out,dense_cap);plan=read(out/'gate-plan.json');pairs=plan['pairs'][task::tasks] if phase=='worker' else [next(p for p in plan['pairs'] if p[0]==p[2]),next(p for p in plan['pairs'] if p[0]!=p[2])]
    result=[];times=[];start=time.perf_counter();cpu=time.process_time()
    panels=[panel] if phase=='worker' else ['primary','dense']
    for p in panels:
        for count,pk in enumerate(pairs,1):
            t=time.perf_counter();rs,cost=one_pair(out,cloud,head,pk,p,plan,iterations);result.extend(rs);times.append(dict(pair=pk,panel=p,seconds=time.perf_counter()-t,breakdown=cost))
            print(json.dumps(dict(panel=p,task=task,done=count,total=len(pairs),pair=pk,seconds=times[-1]['seconds'])),flush=True)
    value=dict(records=result,timing=times,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,iterations=iterations,dense_cap=dense_cap)
    if phase=='worker':compress(out,panel,task,value)
    else:
        with gzip.open(out/'amended-pilot.json.gz','wt') as f:json.dump(clean(value),f,separators=(',',':'),allow_nan=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['pilot','worker']);p.add_argument('--out',required=True);p.add_argument('--panel',choices=['primary','dense'],default='primary');p.add_argument('--task',type=int,default=0);p.add_argument('--tasks',type=int,default=64);p.add_argument('--dense-cap',type=int,default=256);p.add_argument('--iterations',type=int,default=4096);a=p.parse_args()
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);main(Path(a.out),a.phase,a.panel,a.task,a.tasks,a.dense_cap,a.iterations)
