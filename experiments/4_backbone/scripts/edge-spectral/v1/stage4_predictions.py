"""Frozen-model prediction-side marginal audit. No training or store writes.

Examples: --models name=/path/to/AllResiduePredictor ... --workers 32.
Existing matching model results are reused, permitting the later double arm.
"""
import argparse,atexit,csv,hashlib,inspect,json,multiprocessing as mp,os,time,warnings,zlib
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from infer import NativeInputs,edge_grid_function,jax,jnp,load
from pkabench.runtime import atomic_json,digest,require_compute
from pkatrain import production_residue as pr
from stage3_spectra import ROOT,centred_matrices,stats as target_stats

SCHEMA='prediction-marginals-v1'
METRICS=['m_S','m_T','c_G4','c_G_M4','c_G_D4','c_G_cross4','c_G_M_attributed4','c_G_D_attributed4','c_D4','c_D5','rho_row','rho_col','rho_mean','spearman_row','spearman_col']
WORK={}


def read(p):return json.loads(Path(p).read_text())


def correlation(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);a=a-a.mean();b=b-b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den>1e-20 else None


@jax.jit
def production_projections(s,t,mask,marginal,double):
    """Use the production losses, including their exact masked target SVDs."""
    def projected(x):
        loss,covered=pr.topk_energy_loss(x[None],t[None],mask[None],jnp.ones(1,bool),4,'global')
        count=jnp.maximum(mask.sum(),1);g=jnp.where(mask,x-jnp.where(mask,x,0.).sum()/count,0.);energy=jnp.square(g).sum()
        return (1-loss)*jnp.maximum(energy,1e-8*count),covered,energy,1-loss
    total,covered,energy,raw=projected(s);pm,_,_,_=projected(marginal);pd,_,_,_=projected(double);minus,_,_,_=projected(marginal-double)
    d4,c4=pr.topk_energy_loss(s[None],t[None],mask[None],jnp.ones(1,bool),4,'double')
    d5,c5=pr.topk_energy_loss(s[None],t[None],mask[None],jnp.ones(1,bool),5,'double')
    return jnp.stack([total,pm,pd,minus,covered,energy,raw,1-d4,c4,1-d5,c5])


def prediction_metrics(s,t,mask,ts=None):
    mask=np.asarray(mask,bool);ri=np.flatnonzero(mask.any(1));ci=np.flatnonzero(mask.any(0));assert np.array_equal(mask,mask.any(1)[:,None]&mask.any(0)[None,:])
    empty={k:None for k in METRICS}
    if not len(ri) or not len(ci):return dict(empty,global_covered=False,D4_covered=False,D5_covered=False,reason='empty_grid')
    sx=np.asarray(s,float)[np.ix_(ri,ci)];tx=np.asarray(t,float)[np.ix_(ri,ci)];assert np.isfinite(sx).all() and np.isfinite(tx).all()
    gs,ds=centred_matrices(sx);ms=gs-ds;gt,dt=centred_matrices(tx);ts=target_stats(tx) if ts is None else ts
    eg=float(np.square(gs).sum());ed=float(np.square(ds).sum());et=float(np.square(gt).sum());edt=float(np.square(dt).sum())
    padded_m=np.zeros_like(s,dtype=np.float32);padded_d=padded_m.copy();padded_m[np.ix_(ri,ci)]=ms;padded_d[np.ix_(ri,ci)]=ds
    q=np.asarray(production_projections(jnp.asarray(s,np.float32),jnp.asarray(t,np.float32),jnp.asarray(mask),jnp.asarray(padded_m),jnp.asarray(padded_d)),float)
    credit=bool(q[4]) and q[5]>0
    cg,cm,cd,cross=(q[0]/q[5],q[1]/q[5],q[2]/q[5],.5*(q[0]-q[3])/q[5]) if credit else (None,)*4
    error=abs(cg-cm-cd-cross) if credit else None
    if error is not None and error>3e-5:raise AssertionError(('projected energy decomposition',error))
    rr=correlation(sx.mean(1),tx.mean(1));rc=correlation(sx.mean(0),tx.mean(0))
    return dict(m_S=(eg-ed)/eg if eg>1e-30 else None,m_T=(et-edt)/et if et>1e-30 else None,c_G4=cg,c_G_M4=cm,c_G_D4=cd,c_G_cross4=cross,
        c_G_M_attributed4=cm+cross/2 if credit else None,c_G_D_attributed4=cd+cross/2 if credit else None,
        c_D4=float(q[7]) if q[8] and ed>1e-30 else None,c_D5=float(q[9]) if q[10] and ed>1e-30 else None,
        rho_row=rr,rho_col=rc,rho_mean=(rr+rc)/2 if rr is not None and rc is not None else None,
        spearman_row=correlation(rankdata(sx.mean(1)),rankdata(tx.mean(1))),spearman_col=correlation(rankdata(sx.mean(0)),rankdata(tx.mean(0))),
        global_covered=bool(q[4]),D4_covered=bool(q[8]),D5_covered=bool(q[10]),prediction_G_energy=eg,prediction_D_energy=ed,target_G_energy=et,target_D_energy=edt,
        target_rank_D=ts['D_numerical_rank'],global_loss_credit=float(q[6]) if q[4] else None,global_energy_floor_active=bool(q[5]<1e-8*mask.sum()),decomposition_abs_error=error)


def initialise(models,cpus=None):
    if cpus:
        index=mp.current_process()._identity[-1]-1;os.sched_setaffinity(0,{cpus[index%len(cpus)]})
    inputs=NativeInputs(ROOT);params={};infos={};functions={};by_name={}
    for name,path in models.items():
        params[name],infos[name]=load(path);key=json.dumps([infos[name]['architecture'],infos[name]['protocol']['production_variant']],sort_keys=True)
        if key not in functions:functions[key]=edge_grid_function(infos[name])
        by_name[name]=functions[key]
    WORK.update(inputs=inputs,params=params,infos=infos,functions=by_name);atexit.register(inputs.close)


def process_chunk(rows,parity=False):
    result={name:[] for name in WORK['params']};parities=[];start=time.perf_counter();cpu=time.process_time()
    cached={}
    if parity and 'p6c-control' in WORK['params']:
        from residue_centres import covered_tokens
        cached,_=covered_tokens(Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench/audits/edge-spectral-v1'),{r['id'] for r in rows})
    for row in rows:
        g,raw,r=WORK['inputs'].graph(row);n=len(raw['nodes']);active=np.asarray(g['node_mask'][1,:n],bool)
        a,b,mask,t=pr.topk_grid(r,active,64,np.random.default_rng([pr.TOPK_SALT,zlib.crc32(row['id'].encode()),1]));tr=t[mask.any(1)][:,mask.any(0)];ts=target_stats(tr)
        gridhash=hashlib.sha256(a.tobytes()+b.tobytes()+mask.tobytes()+t.tobytes()).hexdigest()
        free=jax.tree.map(lambda x:jnp.asarray(x[1]),g);cls='abag_fv' if row.get('unit')=='Fv' else 'abag_other' if row['stratum']=='Ab/Ag' else row['stratum']
        for name,p in WORK['params'].items():
            began=time.perf_counter();s=np.asarray(WORK['functions'][name](p,free,jnp.asarray(a),jnp.asarray(b)));assert np.isfinite(s).all()
            metric=prediction_metrics(s,t,mask,ts);result[name].append(dict(id=row['id'],cls=cls,n=n,shape=list(tr.shape),grid_sha256=gridhash,seconds=time.perf_counter()-began,**metric))
            if parity and name=='p6c-control':
                z=jnp.asarray(cached[row['id']]['p6c-control'][1]);ref=np.asarray(pr.pair_logits(p,z,jnp.asarray(np.repeat(a,64)),jnp.asarray(np.tile(b,64)))).reshape(64,64);error=float(np.max(np.abs(s-ref)))
                np.testing.assert_allclose(s,ref,atol=5e-5,rtol=1e-5);parities.append(dict(id=row['id'],max_abs_logit_error=error))
    return dict(records=result,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,control_cache_parity=parities)


def model_specs(items):
    result={}
    for item in items:
        name,path=item.split('=',1)
        if not name or '/' in name or name in result:raise ValueError('unique filename-safe model names required')
        path=str(Path(path).expanduser().resolve());info=read(Path(path)/'model.json');assert digest(Path(path)/'params.npz')==info['params_sha256'];result[name]=path
    return result


def cohort_rows():
    with (ROOT/'pool/pinder-val.tsv').open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
    manifest=read(ROOT/'runtime/training/gqt-production-v2/pinder/manifest-v1.json');by={r['id']:r for r in manifest['records'] if r['split']=='val'};assert {r['id'] for r in rows}==set(by) and len(rows)==783
    return sorted(rows,key=lambda r:r['id']),manifest,by


def fingerprint():
    import inspect
    return dict(schema=SCHEMA,manifest_sha256=digest(ROOT/'runtime/training/gqt-production-v2/pinder/manifest-v1.json'),grid_sha256=hashlib.sha256(inspect.getsource(pr.topk_grid).encode()).hexdigest(),salt=pr.TOPK_SALT,visit=1,cap=64,free_pass='unmasked, dropout=0; normalised aux_redge tokens',metrics_definition='production loss projectors; marginal/interaction matrices from stage3 centred_matrices')


def bootstrap(records,control,replicates=2000,fields=METRICS):
    baseline={r['id']:r for r in control};summaries={}
    for cls in ['abag_fv','abag_other','hetero','homo']:
        rows=sorted([r for r in records if r['cls']==cls],key=lambda r:r['id']);n=len(rows);draw=np.random.default_rng([20261123,4,zlib.crc32(cls.encode())]).integers(0,n,size=(replicates,n));metrics={}
        for field in fields:
            x=np.array([r.get(field) if r.get(field) is not None else np.nan for r in rows]);y=np.array([baseline[r['id']].get(field) if baseline[r['id']].get(field) is not None else np.nan for r in rows]);common=np.isfinite(x)&np.isfinite(y)
            x=np.where(common,x,np.nan);y=np.where(common,y,np.nan)
            if not common.any():metrics[field]=dict(n=0);continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning);xm=np.nanmedian(x[draw],axis=1);ym=np.nanmedian(y[draw],axis=1);dm=xm-ym;means=np.nanmean(x[draw]-y[draw],axis=1);paired=np.nanmedian((x-y)[draw],axis=1)
            metrics[field]=dict(n=int(common.sum()),median_model=float(np.nanmedian(x)),median_control=float(np.nanmedian(y)),delta_median=float(np.nanmedian(x)-np.nanmedian(y)),ci95_median=np.nanquantile(dm,[.025,.975]).tolist(),delta_mean=float(np.nanmean(x-y)),ci95_mean=np.nanquantile(means,[.025,.975]).tolist(),median_paired_delta=float(np.nanmedian(x-y)),ci95_paired_delta=np.nanquantile(paired,[.025,.975]).tolist())
        summaries[cls]=dict(records=n,metrics=metrics)
    return summaries


def save_model(out,name,path,records,control,control_name,cost):
    info=read(Path(path)/'model.json');value=dict(schema=SCHEMA,name=name,path=path,model_sha256=info['params_sha256'],model_json_sha256=digest(Path(path)/'model.json'),selected_epoch=info.get('selected_epoch'),seed=info['protocol'].get('seed'),fingerprint=fingerprint(),control=control_name,control_sha256=read(out/f'{control_name}.json')['model_sha256'] if name!=control_name else info['params_sha256'],records=records,summary=bootstrap(records,control),bootstrap_replicates=2000,cost=cost)
    atomic_json(out/f'{name}.json',value)
    fields=['id','cls','n','shape','grid_sha256',*METRICS,'prediction_G_energy','prediction_D_energy','global_covered','D4_covered','D5_covered','target_rank_D','decomposition_abs_error']
    with (out/f'{name}.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(fields)
        for row in records:w.writerow([row.get(k) for k in fields])


def run(out,models,control_name,workers,phase):
    out.mkdir(exist_ok=True);rows,manifest,by=cohort_rows();cpus=sorted(os.sched_getaffinity(0));assert workers<=len(cpus);old={};pending={}
    if phase=='pilot':
        selected=[]
        for cls in ['abag_fv','abag_other','hetero','homo']:
            group=[r for r in rows if ('abag_fv' if r.get('unit')=='Fv' else 'abag_other' if r['stratum']=='Ab/Ag' else r['stratum'])==cls];group.sort(key=lambda r:by[r['id']]['n']);selected += [group[i] for i in np.linspace(0,len(group)-1,3,dtype=int)]
        initialise(models);value=process_chunk(selected,True);value['models']={n:read(Path(p)/'model.json')['params_sha256'] for n,p in models.items()};atomic_json(out/'pilot.json',value);print(json.dumps(dict(pilot_records=len(selected),wall_seconds=value['wall_seconds'],cpu_seconds=value['cpu_seconds'],parity_cases=len(value['control_cache_parity']))),flush=True);return
    for name,path in models.items():
        cached=out/f'{name}.json';info=read(Path(path)/'model.json')
        if cached.exists():
            item=read(cached);assert item['fingerprint']==fingerprint() and item['model_sha256']==info['params_sha256'] and {r['id'] for r in item['records']}=={r['id'] for r in rows};old[name]=item['records']
        else:pending[name]=path
    if control_name not in models:raise ValueError('include the control in --models (cached results will be reused)')
    results={name:[] for name in pending};cost=[]
    if pending:
        groups=defaultdict(list)
        for r in rows:groups[next(b for b in manifest['bucket_policy']['bounds'] if by[r['id']]['n']<=b)].append(r)
        chunks=[g[i:i+32] for bucket,g in sorted(groups.items(),reverse=True) for i in range(0,len(g),32)]
        start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=min(workers,len(chunks)),mp_context=mp.get_context('spawn'),initializer=initialise,initargs=(pending,cpus)) as pool:
            futures=[pool.submit(process_chunk,c) for c in chunks]
            for count,future in enumerate(as_completed(futures),1):
                part=future.result();cost.append({k:part[k] for k in ['wall_seconds','cpu_seconds']})
                for name,records in part['records'].items():results[name]+=records
                print(json.dumps(dict(chunks_done=count,chunks_total=len(chunks),records_done=len(next(iter(results.values()))),wall_seconds=time.perf_counter()-start)),flush=True)
        for name,records in results.items():assert len(records)==783 and len({r['id'] for r in records})==783;old[name]=sorted(records,key=lambda r:r['id'])
    control=old[control_name]
    for name in [control_name,*[n for n in models if n!=control_name]]:
        if name in pending:save_model(out,name,models[name],old[name],control,control_name,cost)
    atomic_json(out/'run-models.json',dict(models=models,control=control_name,records=783,classes=dict(Counter(r['cls'] for r in control)),fingerprint=fingerprint(),reused=[n for n in models if n not in pending],cpu_only=True,optimizer_updates=0))
    print(json.dumps(dict(complete=list(models),reused=[n for n in models if n not in pending])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['pilot','run']);p.add_argument('--out',required=True);p.add_argument('--models',nargs='+',required=True);p.add_argument('--control',default='p6c-control');p.add_argument('--workers',type=int,default=1);a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);run(Path(a.out),model_specs(a.models),a.control,a.workers,a.phase)
