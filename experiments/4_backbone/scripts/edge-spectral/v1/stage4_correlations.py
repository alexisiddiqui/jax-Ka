"""Analysis-only signed alignment audit on the frozen Stage 4 validation grids."""
import argparse,csv,hashlib,json,multiprocessing as mp,os,time,zlib
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,digest,require_compute
import stage4_predictions as old
from stage4_report import CLASSES,LABELS,delta,f
from residue_centres import covered_tokens

NAMES=['p6c-control','p6c-topkc026-s17','p6c-q03','p6c-topkdk5c026-s17']
FIELDS=['r_D','r_G','norm_D_over_G']
TOKEN_ROOT=Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench/audits/edge-spectral-v1')
CACHE={}


def signed_metrics(s,t):
    gs,ds=old.centred_matrices(s);gt,dt=old.centred_matrices(t)
    ng,nd,nt,ndt=[float(np.linalg.norm(x)) for x in [gs,ds,gt,dt]]
    # Drop only zero/numerically zero vectors, not rank<k targets. D(T) can be
    # roundoff-sized for an additive target; that is not a measurable direction.
    def pearson(x,y,valid):
        return old.correlation(x.ravel(),y.ravel()) if valid else None
    gvalid=ng>1e-12*np.linalg.norm(s) and nt>1e-12*np.linalg.norm(t)
    return dict(r_D=pearson(ds,dt,nd>1e-12*ng and ndt>1e-12*nt),
        r_G=pearson(gs,gt,gvalid),norm_D_over_G=nd/ng if ng>0 else None)


def initialise(models,cpus,out):
    old.initialise(models,cpus)
    CACHE.update({n:{r['id']:r for r in old.read(out/f'{n}.json')['records']} for n in NAMES})


def chunk(rows):
    tokens,_=covered_tokens(TOKEN_ROOT,{r['id'] for r in rows});records={n:[] for n in NAMES};arrays={}
    errors={n:dict(energy_relative=0.,marginal_share_absolute=0.) for n in NAMES}
    for row in rows:
        cid=row['id'];g,raw,r=old.WORK['inputs'].graph(row)
        active=np.asarray(g['node_mask'][1,:len(raw['nodes'])],bool)
        a,b,mask,t=old.pr.topk_grid(r,active,64,np.random.default_rng([old.pr.TOPK_SALT,zlib.crc32(cid.encode()),1]))
        gridhash=hashlib.sha256(a.tobytes()+b.tobytes()+mask.tobytes()+t.tobytes()).hexdigest()
        ri,ci=mask.any(1),mask.any(0);tx=t[ri][:,ci];arrays[cid+'/target']=tx
        assert np.array_equal(mask,ri[:,None]&ci[None,:])
        free=old.jax.tree.map(lambda x:old.jnp.asarray(x[1]),g)
        for n in NAMES:
            cached=CACHE[n][cid];assert cached['grid_sha256']==gridhash and list(tx.shape)==cached['shape']
            if n==NAMES[0]:
                z=old.jnp.asarray(tokens[cid][n][1]);p=old.WORK['params'][n]
                s=np.asarray(old.pr.pair_logits(p,z,old.jnp.asarray(np.repeat(a,64)),old.jnp.asarray(np.tile(b,64)))).reshape(64,64)
            else:s=np.asarray(old.WORK['functions'][n](old.WORK['params'][n],free,old.jnp.asarray(a),old.jnp.asarray(b)))
            sx=s[ri][:,ci];assert np.isfinite(sx).all();values=signed_metrics(sx,tx)
            gs,ds=old.centred_matrices(sx);eg=float(np.square(gs).sum());ed=float(np.square(ds).sum())
            # Independent checks against the previous inference, including control
            # tokens whose separately compiled forward pass differs by a few ulps.
            relative=max(abs(eg-cached['prediction_G_energy'])/max(cached['prediction_G_energy'],1e-30),abs(ed-cached['prediction_D_energy'])/max(cached['prediction_D_energy'],1e-30))
            ms_error=abs((eg-ed)/eg-cached['m_S']);errors[n]['energy_relative']=max(errors[n]['energy_relative'],relative);errors[n]['marginal_share_absolute']=max(errors[n]['marginal_share_absolute'],ms_error)
            assert relative<1e-4 and ms_error<1e-5,(cid,n,relative,ms_error)
            np.testing.assert_allclose(values['norm_D_over_G']**2,1-cached['m_S'],rtol=1e-4,atol=1e-8)
            arrays[cid+'/'+n]=sx
            records[n].append(dict(id=cid,cls=cached['cls'],grid_sha256=gridhash,shape=list(tx.shape),**values))
    return records,arrays,errors


def analytic_checks():
    t=np.array([[1.,2.,0.],[4.,1.,3.],[0.,3.,2.]])
    for sign in [-1,1]:
        x=signed_metrics(sign*t,t)
        np.testing.assert_allclose([x['r_D'],x['r_G']],[sign,sign],atol=1e-12)
    x=signed_metrics(np.arange(3.)[:,None]+2*np.arange(3.)[None,:]+1e-3*t,t)
    np.testing.assert_allclose(x['r_D'],1,atol=1e-12);assert x['norm_D_over_G']<.01
    assert signed_metrics(np.ones((3,3)),t)['r_G'] is None
    assert signed_metrics(t,np.ones((3,3)))['r_D'] is None
    assert signed_metrics(t,np.arange(3.)[:,None]+np.arange(3.)[None,:])['r_D'] is None


def run(out,workers):
    analytic_checks();destination=out/'stage4c';rows,manifest,by=old.cohort_rows()
    models={n:old.read(out/f'{n}.json')['path'] for n in NAMES};cpus=sorted(os.sched_getaffinity(0));assert workers<=len(cpus)
    for n in NAMES:assert old.read(out/f'{n}.json')['fingerprint']==old.fingerprint()
    groups={}
    for r in rows:
        bucket=next(b for b in manifest['bucket_policy']['bounds'] if by[r['id']]['n']<=b);groups.setdefault(bucket,[]).append(r)
    chunks=[group[i:i+32] for _,group in sorted(groups.items(),reverse=True) for i in range(0,len(group),32)]
    records={n:[] for n in NAMES};arrays={};errors={n:dict(energy_relative=0.,marginal_share_absolute=0.) for n in NAMES};start=time.monotonic()
    with ProcessPoolExecutor(max_workers=min(workers,len(chunks)),mp_context=mp.get_context('spawn'),initializer=initialise,initargs=(models,cpus,out)) as pool:
        futures=[pool.submit(chunk,c) for c in chunks]
        for i,future in enumerate(as_completed(futures),1):
            part,matrix,err=future.result();arrays.update(matrix)
            for n in NAMES:
                records[n]+=part[n]
                for k in errors[n]:errors[n][k]=max(errors[n][k],err[n][k])
            print(json.dumps(dict(chunks=i,total=len(chunks),records=len(records[NAMES[0]]),seconds=time.monotonic()-start)),flush=True)
    with (destination/'grid-logits.npz').open('xb') as stream:np.savez_compressed(stream,**arrays)
    summaries={};fractions={}
    for n in NAMES:
        records[n].sort(key=lambda r:r['id']);assert len(records[n])==783 and len({r['id'] for r in records[n]})==783
        summaries[n]=old.bootstrap(records[n],records[NAMES[0]],fields=FIELDS);fractions[n]={}
        for cls in CLASSES:
            group=[r for r in records[n] if r['cls']==cls];fractions[n][cls]={}
            for field in ['r_D','r_G']:
                finite=[r[field] for r in group if r[field] is not None]
                fractions[n][cls][field]=dict(negative=sum(v<0 for v in finite),finite=len(finite),undefined=len(group)-len(finite),fraction_negative=sum(v<0 for v in finite)/len(finite) if finite else None)
    atomic_json(destination/'signed-alignment.json',dict(models=NAMES,records=records,summary=summaries,fractions=fractions,bootstrap_replicates=2000,
        zero_definition='Pearson undefined for zero/numerically zero direction; norm(D) <= 1e-12 norm(G), norm(G) <= 1e-12 norm(raw). No target rank-k filter.',
        control_inference='reused frozen free tokens; aux_redge pair head only',other_models='same Stage 4 inference function replayed; original signed products were not saved',model_SHA256={n:old.read(out/f'{n}.json')['model_sha256'] for n in NAMES}))
    with (destination/'signed-alignment.tsv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['model','id','cls','grid_sha256','shape',*FIELDS],delimiter='\t');writer.writeheader()
        for n in NAMES:
            for r in records[n]:writer.writerow(dict(model=n,**r))
    unchanged={p:digest(Path(p))==h for p,h in old.read(destination/'before-pins.json').items()};assert all(unchanged.values())
    assert (out.parent/'REPORT.md').read_bytes()==(destination/'REPORT-before.md').read_bytes()
    # These are descriptive sign/scale results, with no optimiser or mutable data input.
    atomic_json(destination/'checks.json',dict(passed=True,records_per_model=783,analytic_checks_passed=True,cache_parity=errors,unchanged_inputs_and_production=unchanged,
        classes={c:summaries[NAMES[0]][c]['records'] for c in CLASSES},CPU_only=True,mem_per_cpu='2G',seconds=time.monotonic()-start,
        script_SHA256=digest(Path(__file__))))
    print(json.dumps(dict(passed=True,cache_parity=errors,seconds=time.monotonic()-start)),flush=True)


def report(out):
    b=out/'stage4c';data=old.read(b/'signed-alignment.json');assert old.read(b/'checks.json')['passed']
    short=dict(zip(NAMES,['control','global k4','q03','double k5']))
    L=['### Stage 4c — signed alignment and interaction scale','',
       'All four frozen models, the same 783 validation complexes and exact Stage 4 grids (verified per-record hashes). Analysis ran on Coulson Slurm, CPU only, with exactly `--mem-per-cpu=2G`; no training or production-code changes. Frozen control FREE tokens were reused. Stage 4 saved energies rather than signed products, so the other three models replayed the existing inference function; all four models were checked against the saved Stage 4 energies and marginal shares. A single packed grid-logit archive now preserves these matrices.','',
       'Pearson r is computed over flattened, real grid entries, using float64 G/D centring. It is signed and compares the full matrices, unlike the squared subspace credits c_D. Zero/numerically zero directions are undefined (D norm ≤10⁻¹² G norm; G norm ≤10⁻¹² raw norm); no rank-k eligibility filter is imposed. Negative fractions use finite r only, with negative/finite counts shown. CIs are paired complex-bootstrap 95% intervals for median(model)−median(control), 2,000 replicates using the Stage 4 class-specific draws; they measure fixed-checkpoint sampling, not seed uncertainty.','',
       '| Class | Model | N finite D / G | Median r_D | Δmedian r_D vs control [95% CI] | r_D < 0 | Median r_G | Δmedian r_G vs control [95% CI] | r_G < 0 | Median ‖D(S)‖ / ‖G(S)‖ |',
       '|---|---|---:|---:|---|---|---:|---|---|---:|']
    for cls in CLASSES:
        for n in NAMES:
            m=data['summary'][n][cls]['metrics'];fra=data['fractions'][n][cls]
            def neg(key):
                r=fra[key];return f'{r["fraction_negative"]:.1%} ({r["negative"]}/{r["finite"]})' if r['finite'] else 'NA'
            L.append(f'| {LABELS[cls]} | {short[n]} | {m["r_D"]["n"]} / {m["r_G"]["n"]} | {f(m["r_D"]["median_model"])} | {delta(m["r_D"])} | {neg("r_D")} | {f(m["r_G"]["median_model"])} | {delta(m["r_G"])} | {neg("r_G")} | {f(m["norm_D_over_G"]["median_model"])} |')
    double=NAMES[-1]
    print(json.dumps({c:dict(r_D=data['summary'][double][c]['metrics']['r_D'],negative=data['fractions'][double][c]['r_D'],scale=data['summary'][double][c]['metrics']['norm_D_over_G']['median_model']) for c in CLASSES}),flush=True)
    # Write the evidence first; choose the plain sign/scale verdict from it in a
    # separate report step, never infer a sign from an unsigned spectral score.
    (b/'REPORT-stage4c-draft.md').write_text('\n'.join(L)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['run','report']);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--workers',type=int,default=1);args=parser.parse_args()
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    if args.phase=='run':run(args.out,args.workers)
    else:report(args.out)
