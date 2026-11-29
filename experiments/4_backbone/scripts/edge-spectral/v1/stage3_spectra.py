"""Training-only crystal target spectra, using the frozen pre-stage-3 grid code."""
import argparse,csv,importlib.util,json,os,time,zlib
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.linalg import svd
from pkabench.runtime import require_compute,atomic_json,digest

ROOT=Path('/home/coulson/oc/lina4225/_runtime/abdata-v6c')


def inputs(out):
    spec=importlib.util.spec_from_file_location('pkatrain.stage3_before',out/'before/production_residue.py');pr=importlib.util.module_from_spec(spec);spec.loader.exec_module(pr)
    path=ROOT/'runtime/training/gqt-production-v2/pinder/manifest-v1.json';manifest=json.loads(path.read_text())
    with (ROOT/'pool/pinder.tsv').open() as f:pool={r['id']:r for r in csv.DictReader(f,delimiter='\t')}
    rows=[]
    for r in manifest['records']:
        if r['split']!='train':continue
        p=pool[r['id']];rows.append(dict(r,cls='abag_fv' if p.get('unit')=='Fv' else 'abag_other' if p['stratum']=='Ab/Ag' else p['stratum']))
    return pr,sorted(rows,key=lambda r:r['id']),path


def marginal_basis(v):
    x=np.c_[np.ones(len(v)),v];u,s,_=svd(x,full_matrices=False,check_finite=False);return u[:,s>max(s[0]*1e-10,1e-12)]


def centred_matrices(t):
    """Global and double centring of a complete real-pair rectangle in float64."""
    t=np.asarray(t,np.float64);mean=t.mean()
    return t-mean,t-t.mean(1,keepdims=True)-t.mean(0,keepdims=True)+mean


def stats(t):
    t=np.asarray(t,np.float64);na,nb=t.shape
    if not na or not nb:return dict(shape=[na,nb],zero=True,G_zero=True,D_zero=True)
    if not np.isfinite(t).all():return dict(shape=[na,nb],failure='nonfinite_target',nonfinite_entries=int((~np.isfinite(t)).sum()),zero=True,G_zero=True,D_zero=True)
    fallbacks=[]
    def decompose(x,**kw):
        try:return svd(x,check_finite=False,**kw)
        except np.linalg.LinAlgError:
            fallbacks.append(x.shape);return svd(x,check_finite=False,lapack_driver='gesvd',**kw)
    mean=t.mean();r=t.mean(1)-mean;c=t.mean(0)-mean;g,d=centred_matrices(t)
    ug,sg,vg=decompose(g,full_matrices=False);ud,sd,vd=decompose(d,full_matrices=False);eg=np.square(sg);ed=np.square(sd);ge=float(eg.sum());de=float(ed.sum());den=na*nb
    G_zero=ge<=1e-12*den;D_zero=de<=1e-12*den;rank=int(np.sum(sd>max(sd[0]*1e-6,1e-8))) if len(sd) else 0
    def cumulative(e):return [float(e[:min(k,len(e))].sum()/e.sum()) if e.sum()>1e-30 else None for k in range(1,17)]
    rank_g=int(np.sum(sg>max(sg[0]*1e-6,1e-8)));k=min(4,rank_g);ql=marginal_basis(r);qr=marginal_basis(c);left=svd(ug[:,:k].T@ql,compute_uv=False,check_finite=False) if k else np.zeros(0);right=svd(vg[:k]@qr,compute_uv=False,check_finite=False) if k else np.zeros(0);marginal=g-d;me=float(np.square(marginal).sum())
    return dict(shape=[na,nb],svd_fallbacks=len(fallbacks),zero=D_zero,G_zero=G_zero,D_zero=D_zero,G_energy=ge,D_energy=de,G_numerical_rank=rank_g,D_numerical_rank=rank,marginal_fraction=(ge-de)/ge if not G_zero else None,G_cumulative=cumulative(eg),D_cumulative=cumulative(ed),
        k90=int(np.searchsorted(np.cumsum(ed),.9*de)+1) if not D_zero else None,D_energy_PR=de**2/np.square(ed).sum() if not D_zero else None,D_singular_PR=float(sd.sum()**2/de) if not D_zero else None,
        left_angles_deg=np.degrees(np.arccos(np.clip(left,0,1))).tolist(),right_angles_deg=np.degrees(np.arccos(np.clip(right,0,1))).tolist(),left_overlap_fraction=float(np.square(left).sum()/k) if k else None,right_overlap_fraction=float(np.square(right).sum()/k) if k else None,
        marginal_energy_captured_by_G4=float(np.square(ug[:,:k].T@marginal@vg[:k].T).sum()/me) if me>1e-30 else None)


def one(pr,table,row):
    start=time.perf_counter();r=table.row(row['id']);active=np.ones(len(r['rsa']),bool);side=pr.interaction_sides(r);drsa=np.clip(np.nan_to_num(r['rsa'][:,1]-r['rsa'][:,0],nan=0),0,1);eligible=(drsa>0)|(np.nan_to_num(r['rsa'][:,1],nan=0)>=pr.SURFACE_RSA)
    counts=[int(np.sum(eligible&(side==s))) for s in np.unique(side)];uncapped=max(counts,default=1);result={}
    for mode,cap in [('cap64',64),('uncapped',max(uncapped,1))]:
        a,b,mask,t=pr.topk_grid(r,active,cap,np.random.default_rng([pr.TOPK_SALT,zlib.crc32(row['id'].encode()),1]));t=t[mask.any(1)][:,mask.any(0)];result[mode]=stats(t)
        if mode=='uncapped':interface_size=int(np.any(t>0,axis=1).sum()+np.any(t>0,axis=0).sum())
    native=r['d']<4+3*np.log(2);contact_size=len(np.unique(np.r_[r['i'][native],r['j'][native]]))
    return dict(id=row['id'],cls=row['cls'],half=row['min_fraction']<=.5+1e-12,n=row['n'],interface_size=interface_size,native_contact_residues=contact_size,eligible=counts,spectra=result,seconds=time.perf_counter()-start)


def main(out,phase,task,tasks):
    pr,rows,path=inputs(out);table=pr.ResidueTable(ROOT/'runtime')
    if phase=='pilot':
        chosen=[]
        for cls in sorted(set(r['cls'] for r in rows)):
            group=sorted([r for r in rows if r['cls']==cls],key=lambda r:r['n']);chosen.extend(group[i] for i in np.linspace(0,len(group)-1,4,dtype=int))
    else:chosen=rows[task::tasks]
    began=time.perf_counter();result=[]
    for i,r in enumerate(chosen,1):
        result.append(one(pr,table,r))
        if phase=='pilot' or i%100==0:print(json.dumps(dict(task=task,done=i,total=len(chosen),seconds=time.perf_counter()-began,last_seconds=result[-1]['seconds'])),flush=True)
    atomic_json(out/('spectra-pilot.json' if phase=='pilot' else f'spectra-{task:03d}.json'),dict(records=result,seconds=time.perf_counter()-began,manifest=str(path),manifest_sha256=digest(path),grid_source_sha256=digest(out/'before/production_residue.py'),salt=pr.TOPK_SALT,visit=1,seed17_does_not_enter_own_visit_stream=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['pilot','worker']);p.add_argument('--out',required=True);p.add_argument('--task',type=int,default=0);p.add_argument('--tasks',type=int,default=64);a=p.parse_args();require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True);main(Path(a.out),a.phase,a.task,a.tasks)
