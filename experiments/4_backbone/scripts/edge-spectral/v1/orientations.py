"""Regenerate paired orientations from EXISTING frozen meshes, no chemistry.

Uses the original paper MATLAB geodesics/patch extraction and frozen weights.
Both orientations are regenerated together: stochastic MDS angles are not mixed
with cached straight descriptors. Scratch patch files are removed per unit.
"""
import argparse,ast,contextlib,io,json,os,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from scipy.io import savemat,loadmat
import scipy.sparse as sp
import jax
from masif_gpu_model import make_forward
from pkatrain.masif_store import MaSIFStore
from pkabench.runtime import atomic_json,require_compute

BASE=Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/anm-pilot-v1')
PAPER=BASE/'masif-paper-runtime-v1'
REPO=Path(__file__).resolve().parents[5]

def functions(path,names=None):
    tree=ast.parse(path.read_text());ns=dict(np=np,sp=sp)
    defs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and (names is None or x.name in names)]
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),ns)
    return ns

def main(out,task,tasks,limit):
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']))
    out=Path(out);inventory=json.loads((out/'coverage-inventory.json').read_text())
    ids=[r['id'] for r in inventory['val'] if r['covered']]+inventory['train_covered']
    store=MaSIFStore(inventory['source']);units=[u['id'] for cid in ids for u in store.parents['pinder',cid]['required_units']]
    selected=units[task::tasks]
    if limit:selected=selected[:limit]
    weights=dict(np.load(PAPER/'weights.npz'));forward=make_forward()
    original=PAPER/'original/source/masif_modules'
    read=functions(original/'read_data_from_matfile.py',{'extract_patch_and_coord'})
    extract=functions(original/'extract_features.py');pack=functions(original/'compute_input_feat.py')
    # The frozen author source uses np.int as the integer conversion function.
    if not hasattr(np,'int'):np.int=int
    dest=out/'orientations';dest.mkdir(exist_ok=True);arrays={};rows=[];began=time.monotonic()
    for k,uid in enumerate(selected):
        rec=store.store.raw(uid);a=rec['arrays'];raw=a['raw_features']
        with tempfile.TemporaryDirectory(prefix='edge-masif-',dir='/tmp') as tmp:
            work=Path(tmp);v=np.round(a['vertices'].astype(np.float64),4)
            savemat(work/'surface.mat',dict(vertices=v,faces=a['faces'].astype(np.float64),charge=raw[:,2].astype(float)*3,
                hbond=raw[:,1].astype(float),hydrophobicity=raw[:,3].astype(float)*4.5))
            jobs=[dict(host_work=str(work))];(work/'jobs.json').write_text(json.dumps(jobs))
            expression="addpath('"+str(REPO/'benchmarks')+"');masif_paper_matlab('"+str(work/'jobs.json')+"','"+str(PAPER)+"');"
            # File-format conversion only, for scipy (h5py is absent in the
            # prescribed host environment). Numeric arrays stay unchanged.
            for name in ['shapes','coords']:
                expression+="x=load('"+str(work/name/'mesh.mat')+"');save('"+str(work/name/'mesh-v7.mat')+"','-struct','x','-v7');"
            p=subprocess.run(['/usr/local/MATLAB/R2021b/bin/matlab','-singleCompThread','-batch',expression],capture_output=True,text=True,timeout=1800,
                             env={**os.environ,'MATLAB_PREFDIR':str(work/'matlab-prefs')})
            if p.returncode:raise RuntimeError(p.stdout[-2000:]+p.stderr[-2000:])
            receipt=json.loads((work/'matlab-receipt.json').read_text())
            if receipt['status']!='complete':raise RuntimeError(receipt)
            obj=loadmat(work/'shapes/mesh-v7.mat',struct_as_record=False)['p1'][0,0]
            shape={name:np.asarray(getattr(obj,name)).T for name in obj._fieldnames}
            coords=sp.csc_matrix(loadmat(work/'coords/mesh-v7.mat',struct_as_record=False)['all_patch_coord'][0,0].p1,dtype=np.float32)
            n=len(v);straight=np.empty((n,80),np.float32);flipped=np.empty_like(straight)
            for start in range(0,n,256):
                patches=[];polar=[]
                for center in range(start,min(start+256,n)):
                    patch,coord=read['extract_patch_and_coord'](center,shape,coords,12.,200);patches.append(patch);polar.append(coord)
                r,t,si,ddc,electro,hb,hyd=extract['extract_features'](patches,polar)
                with contextlib.redirect_stdout(io.StringIO()):rho,theta,f,m=pack['compute_input_feat'](r,t,si,ddc,hb,electro,200,list_hphob=hyd)
                nn=len(f);inputs=[np.asarray(x,np.float32) for x in [f,rho,theta,m[:,:,0]]]
                inputs=[np.pad(x,[(0,256-nn)]+[(0,0)]*(x.ndim-1)) for x in inputs]
                straight[start:start+nn]=np.asarray(forward(weights,*inputs))[:nn]
                feat=-inputs[0];feat[:,:,-1]*=-1;angle=np.float32(2*np.pi)-inputs[2]
                flipped[start:start+nn]=np.asarray(forward(weights,feat,inputs[1],angle,inputs[3]))[:nn]
            if not np.isfinite(straight).all() or not np.isfinite(flipped).all():raise FloatingPointError(uid)
            arrays[f'{k}/straight']=straight;arrays[f'{k}/flipped']=flipped
            arrays[f'{k}/owner']=a['canonical_residue_ids'][a['owner']]
            rows.append(dict(id=uid,cid=rec['metadata']['cid'],split=rec['metadata']['split'],key=k,vertices=n,
                cached_straight_rmse=float(np.sqrt(np.mean((straight-a['descriptors'])**2))),
                cached_straight_max_error=float(np.max(np.abs(straight-a['descriptors']))),matlab=receipt))
            print(json.dumps(dict(task=task,done=k+1,total=len(selected),seconds=time.monotonic()-began)),flush=True)
    with (dest/f'part-{task:03d}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    atomic_json(dest/f'part-{task:03d}.json',dict(records=rows,paired_regeneration=True,
        checkpoint=store.store.manifest['provenance']['checkpoint_sha256'],geometry_source='existing cached meshes rounded back to original 4-decimal PLY coordinates',
        flip='author construct_batch: negate shape index, DDC, hbond and electrostatics; preserve hydrophobicity; theta=2*pi-theta',seconds=time.monotonic()-began))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--task',type=int,default=0);p.add_argument('--tasks',type=int,default=1);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();main(a.out,a.task,a.tasks,a.limit)
