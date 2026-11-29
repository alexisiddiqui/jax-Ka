"""Pack the fixed matching grid, then complex-bootstrap its original partner gates."""
import argparse,csv,gzip,json,os,time
from collections import Counter
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,require_compute
from static_score import read,clean
from centred_score import contact_bootstrap
from diagnose import D

CONTROLS=['real','shuffle','geometry']
GATES=['vary_antibody','vary_antigen','abag_swap_role_matched','wrong_antibody','swap']
FIELDS=dict(spectral=['eigenvalue','affinity_sum','validated'],ransac=['count','weighted','validated_count','validated_weighted'])


def method(row):return tuple(row[k] for k in ['candidate','kind','kernel','pass_id'])


def collect(out,panel):
    plan=read(out/'gate-plan.json');paths=sorted((out/'amended-scores').glob(panel+'-*.json.gz'));assert len(paths)==128,len(paths)
    pairs=[tuple(x) for x in plan['pairs']];pi={p:i for i,p in enumerate(pairs)};ids=plan['ids'];ci={c:i for i,c in enumerate(ids)}
    with gzip.open(paths[0],'rt') as f:first=json.load(f)
    methods=sorted({method(r) for r in first['records']});mi={m:i for i,m in enumerate(methods)};nm=len(methods);n=len(pairs)
    score=np.full((nm,3,n,4),np.nan);seen=np.zeros((nm,3,n),bool);offset=np.r_[0,np.cumsum([len(plan['native'][c]['eval']) for c in ids])];iface=np.full((nm,3,offset[-1]),np.nan)
    # RMSD, within5, valid, clash, reflection, unvalidated-within5, directional-clash, directional-reflection.
    pose=np.full((nm,3,len(ids),8),np.nan);pr=np.full((nm,3,n,2),np.nan);candidates=np.full((nm,3,n,2),-1,np.int32);accepted=candidates.copy();residual=np.full((nm,3,n),np.nan)
    costs=[];walls=[];cpus=[]
    for path in paths:
        with gzip.open(path,'rt') as f:value=json.load(f)
        costs.extend(value['timing']);walls.append(value['wall_seconds']);cpus.append(value['cpu_seconds']);assert value['iterations']==4096 and value['dense_cap']==256
        for r in value['records']:
            m=mi[method(r)];control=CONTROLS.index(r['control']);pair=pi[tuple(r['pair'])];assert not seen[m,control,pair];seen[m,control,pair]=True
            values=[r['scores'][k] for k in FIELDS[r['kind']]];assert np.isfinite(values).all();score[m,control,pair,:len(values)]=values
            candidates[m,control,pair]=r['candidates'];accepted[m,control,pair]=r.get('accepted',[-1,-1])
            if r['kind']=='spectral':pr[m,control,pair]=[r['participation'],r['participation_fraction']];residual[m,control,pair]=r['eigen_residual']
            if 'interface' in r:
                c=ci[r['pair'][0]];idx=plan['native'][ids[c]]['eval'];iface[m,control,offset[c]:offset[c+1]]=np.asarray(r['interface'])[idx];p=r['pose']
                pose[m,control,c]=[p['interface_RMSD'] if p['interface_RMSD'] is not None else np.nan,p['within5'],p['valid'],p['clash'],p['reflection'],p.get('unvalidated_within5',False),r['clash_fraction'],r['reflection_fraction']]
    assert seen.all() and np.isfinite(iface).all() and np.isfinite(pose[...,1:]).all();assert np.all(candidates>=0)
    expected=(180 if panel=='primary' else 72);assert nm==expected,(nm,expected);assert len(costs)==n and len({tuple(x['pair']) for x in costs})==n
    labels=np.concatenate([np.asarray(plan['native'][c]['label'],bool)[plan['native'][c]['eval']] for c in ids]);baseline=np.concatenate([np.asarray(plan['native'][c]['p6c_interface'])[plan['native'][c]['eval']] for c in ids])
    with (out/f'collected-{panel}.npz').open('xb') as f:np.savez_compressed(f,score=score,interface=iface,pose=pose,participation=pr,candidates=candidates,accepted=accepted,residual=residual,offset=offset,labels=labels,p6c_interface=baseline)
    atomic_json(out/f'collected-{panel}.json',clean(dict(methods=methods,controls=CONTROLS,fields=FIELDS,ids=ids,pairs=pairs,rows=int(seen.sum()),complete=True,iterations=4096,dense_cap=256,cost=dict(worker_wall_seconds=walls,worker_cpu_seconds=cpus,pairs=costs),residual_quantiles=np.quantile(residual[np.isfinite(residual)],[0,.5,.9,.99,1]))))
    print(json.dumps(dict(panel=panel,methods=nm,rows=int(seen.sum()),wall_sum=sum(walls),cpu_sum=sum(cpus))),flush=True)


def estimate(values):
    return dict(value=float(values[0]),ci95=np.nanquantile(values[1:],[.025,.975]).tolist())


def eval_candidate(out,panel,candidate,bootstraps):
    start=time.perf_counter();info=read(out/f'collected-{panel}.json');plan=read(out/'gate-plan.json');ids=info['ids'];ci={c:i for i,c in enumerate(ids)};pi={tuple(p):i for i,p in enumerate(info['pairs'])};result=[];interfaces=[];poses=[];participation=[]
    with np.load(out/f'collected-{panel}.npz') as f:arrays={k:f[k] for k in f.files}
    chosen=[i for i,m in enumerate(info['methods']) if m[0]==candidate];assert chosen
    offsets=arrays['offset'];native=np.array([pi[(c,'Ab',c,'Ag')] for c in ids]);interface={};posecache={}
    for scope,V in plan['eligible_ids'].items():
        sel=np.array([ci[c] for c in V]);w=np.random.default_rng([20261125,len(V)]).multinomial(len(V),np.full(len(V),1/len(V)),size=bootstraps);w=np.vstack([np.ones(len(V),int),w]);who={c:i for i,c in enumerate(V)}
        label=[arrays['labels'][offsets[i]:offsets[i+1]] for i in sel];p6c=[arrays['p6c_interface'][offsets[i]:offsets[i+1]] for i in sel];base_contact=contact_bootstrap(label,p6c,w)
        base_point=[D['binary_metrics'](y,s) for y,s in zip(label,p6c)]
        base_contact['macro_auroc']=w@np.array([p['auroc'] for p in base_point])/len(V);base_contact['macro_ap']=w@np.array([p['average_precision'] for p in base_point])/len(V)
        gates={};base={}
        for gate in GATES:
            events=[e for e in plan['events'][scope] if e['kind']==gate];owners=np.array([who[e['id']] for e in events]);decoy=np.array([pi[tuple(e['pair'])] for e in events]);nat=np.array([native[ci[e['id']]] for e in events]);counts=np.bincount(owners,minlength=len(V));baseline=np.bincount(owners,weights=[e['p6c_win'] for e in events],minlength=len(V))
            macro=gate.startswith('vary_');den=(counts>0).astype(float) if macro else counts.astype(float);sums=np.divide(baseline,counts,out=np.zeros_like(baseline),where=counts>0) if macro else baseline
            boot=(w@sums)/np.maximum(w@den,1);base[gate]=boot;gates[gate]=(owners,decoy,nat,counts,den,macro,len(events))
        for m in chosen:
            key=info['methods'][m];kind=key[1];scores=arrays['score'][m];rankboot={};contact={};poseboot={}
            for control in range(3):
                for field,k in enumerate(FIELDS[kind]):
                    for gate,(owners,decoy,nat,counts,den,macro,total) in gates.items():
                        d=scores[control,nat,field]-scores[control,decoy,field];win=np.where(d==0,.5,(d>0).astype(float));sums=np.bincount(owners,weights=win,minlength=len(V))
                        if macro:sums=np.divide(sums,counts,out=np.zeros_like(sums),where=counts>0)
                        rankboot[control,k,gate]=(w@sums)/np.maximum(w@den,1)
                ss=[arrays['interface'][m,control,offsets[i]:offsets[i+1]] for i in sel];contact[control]=contact_bootstrap(label,ss,w)
                point=[D['binary_metrics'](y,s) for y,s in zip(label,ss)];contact[control]['macro_auroc']=w@np.array([p['auroc'] for p in point])/len(V);contact[control]['macro_ap']=w@np.array([p['average_precision'] for p in point])/len(V)
                ps=arrays['pose'][m,control,sel];poseboot[control]={name:w@ps[:,j]/len(V) for j,name in [(1,'within5'),(2,'valid'),(3,'clash'),(4,'reflection'),(5,'unvalidated_within5'),(6,'directional_clash'),(7,'directional_reflection')]}
                # RMSD distribution includes every fitted pose, whether or not it passes the postchecks.
                p=ps[:,0];poses.append(dict(scope=scope,panel=panel,method=key,control=CONTROLS[control],records=len(V),fitted=int(np.isfinite(p).sum()),rmsd_quantiles=np.nanquantile(p,[0,.25,.5,.75,1]).tolist() if np.isfinite(p).any() else None,metrics={name:estimate(b) for name,b in poseboot[control].items()}))
                if kind=='spectral':
                    used={tuple(e['pair']) for e in plan['events'][scope]};dec=np.array([pi[p] for p in sorted(used) if not (p[0]==p[2] and p[1]=='Ab' and p[3]=='Ag')]);p=arrays['participation'][m,control]
                    participation.append(dict(scope=scope,panel=panel,method=key,control=CONTROLS[control],native_count=len(sel),decoy_count=len(dec),native_median=np.nanmedian(p[native[sel]],axis=0).tolist(),decoy_median=np.nanmedian(p[dec],axis=0).tolist()))
            # Paired pose differences use the same complex multiplicities; p6c has no rigid-pose output.
            real_pose=next(r for r in reversed(poses) if r['control']=='real')
            real_pose['delta']={name:{field:estimate(b-poseboot[control][field]) for field,b in poseboot[0].items()} for control,name in [(1,'shuffle'),(2,'geometry')]}
            for k in FIELDS[kind]:
                for gate in GATES:
                    b=rankboot[0,k,gate];result.append(dict(scope=scope,panel=panel,method=key,score=k,gate=gate,records=len(V),comparisons=gates[gate][-1],real=estimate(b),shuffle=estimate(rankboot[1,k,gate]),geometry=estimate(rankboot[2,k,gate]),p6c=estimate(base[gate]),delta={name:estimate(b-other) for name,other in [('shuffle',rankboot[1,k,gate]),('geometry',rankboot[2,k,gate]),('p6c',base[gate])]}))
            interfaces.append(dict(scope=scope,panel=panel,method=key,records=len(V),residues=sum(map(len,label)),positives=sum(int(y.sum()) for y in label),metrics={name:dict(real=estimate(b),shuffle=estimate(contact[1][name]),geometry=estimate(contact[2][name]),p6c=estimate(base_contact[name]) if name in base_contact else None,delta={control:estimate(b-other[name]) for control,other in [('shuffle',contact[1]),('geometry',contact[2]),('p6c',base_contact)] if name in other}) for name,b in contact[0].items()}))
            # Native interface recovery in pass 1 versus rescue in pass 2, without selecting hyperparameters on labels.
            if key[3]==1:
                other=info['methods'].index([key[0],key[1],key[2],2]);p1=arrays['pose'][m,0,sel,1];p2=arrays['pose'][other,0,sel,1];anypose=np.maximum(p1,p2)
                poses.append(dict(scope=scope,panel=panel,method=key,control='pass_comparison',records=len(V),pass1=int(p1.sum()),pass2=int(p2.sum()),any_pass=int(anypose.sum()),pass2_only=int(((p2>0)&(p1==0)).sum()),pass1_fraction_of_recovered=float(p1.sum()/anypose.sum()) if anypose.sum() else None))
    dest=out/'evaluations';dest.mkdir(exist_ok=True);atomic_json(dest/f'{panel}-{candidate}.json',clean(dict(ranking=result,interface=interfaces,pose=poses,participation=participation,bootstrap_replicates=bootstraps,seconds=time.perf_counter()-start)))
    print(json.dumps(dict(panel=panel,candidate=candidate,seconds=time.perf_counter()-start,ranking_rows=len(result))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['collect','evaluate']);p.add_argument('--out',required=True);p.add_argument('--panel',choices=['primary','dense'],required=True);p.add_argument('--candidate');p.add_argument('--bootstraps',type=int,default=2000);a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    if a.phase=='collect':collect(Path(a.out),a.panel)
    else:eval_candidate(Path(a.out),a.panel,a.candidate,a.bootstraps)
