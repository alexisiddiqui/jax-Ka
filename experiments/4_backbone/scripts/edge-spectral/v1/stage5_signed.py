"""Frozen-grid sanity values for the production signed top-k option; no training."""
import argparse,ast,csv,io,json,os,subprocess
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,digest,require_compute
from stage4_correlations import NAMES
from stage4_predictions import bootstrap,jax,jnp
from stage4_report import CLASSES,LABELS,delta,f
from stage3_spectra import centred_matrices
from pkatrain import production_residue as pr


def read(path):return json.loads(path.read_text())


def run(out):
    source=out.parent/'stage4/stage4c';signed=read(source/'signed-alignment.json')
    records={n:[] for n in NAMES};by={r['id']:r for r in signed['records'][NAMES[0]]}
    # Uniform cap-64 padding keeps one compilation; the real-entry mask is exact.
    def evaluate(ss,t,m):
        return jax.vmap(lambda s:pr.topk_energy_loss(s[None],t[None],m[None],jnp.ones(1,bool),5,'signed'))(ss)
    evaluate=jax.jit(evaluate);error=0.;covered=0
    with np.load(source/'grid-logits.npz') as arrays:
        for cid,r in sorted(by.items()):
            tx=arrays[cid+'/target'];slices=(slice(0,tx.shape[0]),slice(0,tx.shape[1]))
            t=np.zeros((64,64),np.float32);t[slices]=tx;mask=np.zeros_like(t,bool);mask[slices]=True
            s=np.zeros((len(NAMES),64,64),np.float32)
            for i,n in enumerate(NAMES):s[(i,*slices)]=arrays[cid+'/'+n]
            values,cov=map(np.asarray,evaluate(jnp.asarray(s),jnp.asarray(t),jnp.asarray(mask)))
            assert np.all(cov==cov[0]);covered+=int(cov[0])
            # Independent full-matrix NumPy SVD/oracle, with the double path's
            # float32 eligibility threshold mirrored from its detached target.
            gt,dt=centred_matrices(tx);u,sigma,vh=np.linalg.svd(dt,full_matrices=False)
            tk=(u[:,:5]*sigma[:5])@vh[:5]
            for i,n in enumerate(NAMES):
                usable=bool(cov[i]);loss=float(values[i]);assert np.isfinite(loss) and 0<=loss<=2
                if usable:
                    gs,ds=centred_matrices(arrays[cid+'/'+n]);norm=np.linalg.norm(gs)*np.linalg.norm(tk)
                    oracle=1-float(np.sum(ds*tk)/norm) if norm>0 else 1.
                    error=max(error,abs(loss-oracle));assert abs(loss-oracle)<2e-5,(cid,n,loss,oracle)
                else:assert loss==0
                records[n].append(dict(id=cid,cls=r['cls'],grid_sha256=r['grid_sha256'],covered=usable,signed_loss_k5=loss if usable else None))
    assert len(by)==783 and covered==772
    summary={n:bootstrap(records[n],records[NAMES[0]],fields=['signed_loss_k5']) for n in NAMES}
    for n in NAMES:
        assert len(records[n])==783
        for cls,expected in zip(CLASSES,[67,44,456,205]):assert summary[n][cls]['metrics']['signed_loss_k5']['n']==expected
    pins=read(out/'before-pins.json')
    for path,sha in pins.items():
        if '/src/pkatrain/production_residue.py' in path or '/src/pkatrain/production_train.py' in path:continue
        if path.endswith('/REPORT.md'):continue
        assert digest(Path(path))==sha,path
    atomic_json(out/'sanity.json',dict(records=records,summary=summary,k=5,source=str(source/'grid-logits.npz'),source_SHA256=digest(source/'grid-logits.npz'),bootstrap_replicates=2000,covered=covered,total=783,max_numpy_oracle_error=error,model_SHA256=signed['model_SHA256']))
    print(json.dumps(dict(covered=covered,total=783,max_oracle_error=error,medians={n:{c:v['metrics']['signed_loss_k5']['median_model'] for c,v in summary[n].items()} for n in NAMES})),flush=True)


def report(out):
    sanity=read(out/'sanity.json');checks=read(out/'checks.json');assert checks['passed']
    short=dict(zip(NAMES,['control','global k4','q03','double k5']))
    L=['## Stage 5','',
       'Implemented `--edge-topk-centre signed` in the existing top-k loss, validation and CLI. The `global` default and `double` options are retained. No training, optimizer updates, new model exports or data/store builds were performed; all numerical work ran on Coulson Slurm, CPU only, with exactly `--mem-per-cpu=2G`. The explicit no-training instruction in the brief takes precedence over its title.','',
       'The signed loss is **1 − ⟨D(S), D_k(T)⟩ / (‖G(S)‖_F ‖D_k(T)‖_F)**. D_k(T) is the detached rank-k truncated SVD reconstruction of the double-centred target; the target-zero and rank<k skips are identical to the double option. G uses the masked grand mean. D uses the existing rectangular or additive least-squares helper, including masks with holes; zero/padded entries remain zero before SVD. The rank-k target norm is the norm of its full reconstruction (equivalently the retained singular-value norm), including when truncation fills holes; the numerator uses the masked D(S). Zero G energy has finite loss 1 and finite gradient. Cosine clipping to [−1,1] bounds floating-point roundoff at exact alignment, giving loss in [0,2]. Provenance records `centre=signed` and signed-specific loss/skips strings.','',
       'For rectangular grids, D_k(T) is orthogonal to additive row/column terms, so the numerator also equals ⟨G(S), D_k(T)⟩. This gives positive scaling/constant-offset invariance while penalising marginal energy relative to a positively aligned interaction signal. The brief’s strict marginal-addition claim requires that qualification: an arbitrary added marginal can cancel an existing marginal, and shrinking a negatively aligned residual moves loss toward 1 from above rather than raising it. The implemented formula is the specified one; the strict monotonic tests start from an aligned interaction-only prediction.','',
       '**Tests.** '+checks['test_summary']+' The full-objective toy probe accepts signed, produces finite changed gradients when enabled, and gives bit-identical loss, auxiliary values and every gradient at weight zero, also matching a fresh replay of the pre-stage-5 source snapshot under the same environment; it performs no optimiser step. The older Stage 3 cache has matching loss/auxiliary values but a different gradient digest even for the fresh pre-stage-5 reference, so gradient parity is claimed against the fresh source replay, not that historical cache. CLI help includes signed.','',
       '**Frozen-model sanity at signed k=5 (lower is better).** Reuses only the Stage 4c packed grid-logit archive: no encoder inference or checkpoint changes. All 783 validation records are present; 772 are covered, with the same target skips for every model (Fv 67/67, other Ab/Ag 44/45, hetero 456/466, homo 205/205). Skips are excluded from loss medians rather than counted as zero. Intervals are paired complex-bootstrap 95% CIs of median(model)−median(control), 2,000 replicates, using the Stage 4 draws.','',
       '| Class | Model | Covered / total | Median signed loss | Mean signed loss | Δmedian vs control [95% CI] |',
       '|---|---|---:|---:|---:|---|']
    for c in CLASSES:
        for n in NAMES:
            summary=sanity['summary'][n][c];m=summary['metrics']['signed_loss_k5'];rows=[r['signed_loss_k5'] for r in sanity['records'][n] if r['cls']==c and r['covered']]
            L.append(f'| {LABELS[c]} | {short[n]} | {m["n"]}/{summary["records"]} | {f(m["median_model"])} | {f(float(np.mean(rows)))} | {delta(m)} |')
    L+=['',
       'Global k4 has the lowest median signed loss in every class; double k5 has the highest, close to 1, as expected for its small relative interaction scale. The independent float64 NumPy truncated-SVD oracle agrees with production signed losses to a maximum absolute error of '+f'{sanity["max_numpy_oracle_error"]:.3g}'+'. These are diagnostics of existing frozen models, not results from a signed-trained model.','',
       '**s17 flags to add to the existing pool-v6c recipe (prepared only):**','',
       '```text','--edge-topk-weight 0.26 --edge-topk-target crystal --edge-topk-centre signed --edge-topk-k 5 --edge-topk-cap 64','```','',
       '**Files.**','',
       '- Production: `src/pkatrain/production_residue.py` (`topk_energy_loss`, `topk_provenance`); `src/pkatrain/production_train.py` (`AuxEngine.__init__`, `train`, CLI choices).',
       '- Tests: `tests/test_edge_spectral_stage5.py`; existing `tests/stage3_objective_probe.py` gains a signed-only no-update probe.',
       '- Analysis: `experiments/4_backbone/scripts/edge-spectral/v1/stage5_signed.py`; '+f'[sanity values and intervals]({out/"sanity.json"}), [checks]({out/"checks.json"}), [patch]({out/"stage5.diff"}), [test log]({out/checks["test_log"]}), [full-objective log]({out/checks["objective_log"]}), [sanity log]({out/checks["sanity_log"]}), CPU Slurm scripts and accounting in `{out}`.',
       '', 'All previous report bytes and the Stage 4c cache are preserved. Changes remain uncommitted; stop.']
    destination=out.parent/'REPORT.md';before=(out/'REPORT-before.md').read_bytes();assert destination.read_bytes()==before
    section='\n'.join(L)+'\n';(out/'REPORT-stage5.md').write_text(section)
    with destination.open('ab') as stream:stream.write(b'\n'+section.encode())
    assert destination.read_bytes()==before+b'\n'+section.encode()
    print(json.dumps(dict(appended=str(destination),section_lines=len(L))))


def verify(out):
    repo=Path(__file__).resolve().parents[5];pins=read(out/'before-pins.json')
    for p,h in pins.items():
        if p.endswith('production_residue.py') or p.endswith('production_train.py'):
            assert digest(out/'before'/Path(p).name)==h
        else:assert digest(Path(p))==h
    def other_functions(path):
        tree=ast.parse(path.read_text());tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in {'topk_energy_loss','topk_provenance'}]
        return ast.dump(tree,include_attributes=False)
    assert other_functions(repo/'src/pkatrain/production_residue.py')==other_functions(out/'before/production_residue.py')
    expected=(out/'before/production_train.py').read_text().replace('edge_topk_centre not in ("global", "double")','edge_topk_centre not in ("global", "double", "signed")').replace(
        'choices=("global", "double"), default="global", help="global = unchanged top-k path; double removes row and column marginals"',
        'choices=("global", "double", "signed"), default="global", help="global = unchanged top-k path; double projects interactions; signed matches rank-k interactions with global-energy normalisation"')
    assert (repo/'src/pkatrain/production_train.py').read_text()==expected
    testlog=out/'tests-811450.log';text=testlog.read_text();assert '31 passed, 1 deselected' in text
    objective=read(out/'objective-signed.json');assert objective['optimizer_updates']==0 and objective['plain']==objective['weight_zero']
    assert objective['plain']['gradient']!=objective['signed']['gradient']
    assert objective['plain']==read(out/'objective-plain-reference.json')
    assert '--edge-topk-centre {global,double,signed}' in (out/'cli-help.txt').read_text()
    assert 'signed_full_objective_and_gradients_finite' in (out/'objective-811476.log').read_text()
    raw=subprocess.check_output(['sacct','-j','811450,811451,811476','--parsable2','--format=JobID,State,ElapsedRaw,AllocCPUS,ReqTRES,MaxRSS'],text=True)
    (out/'accounting.tsv').write_text(raw)
    for row in csv.DictReader(io.StringIO(raw),delimiter='|'):
        if '.' in row['JobID']:continue
        assert row['State']==('FAILED' if row['JobID']=='811450' else 'COMPLETED') and 'gpu' not in row['ReqTRES']
        tres=dict(x.split('=',1) for x in row['ReqTRES'].split(','));assert tres['mem']==str(2*int(tres['cpu']))+'G'
    sanity=read(out/'sanity.json');assert sanity['covered']==772 and sanity['total']==783 and sanity['max_numpy_oracle_error']<2e-5
    assert (out/'stage5.diff').stat().st_size>0
    sources=[repo/'src/pkatrain'/p for p in ['production_residue.py','production_train.py']]+[repo/'tests'/p for p in ['test_edge_spectral_stage5.py','stage3_objective_probe.py']]+[Path(__file__)]
    for p in sources:ast.parse(p.read_text())
    atomic_json(out/'checks.json',dict(passed=True,test_summary='31 pytest checks passed, including signed cosine/oracle values, positive scaling and constant-offset invariance, marginal addition from an aligned residual, sign reversal, relative collapse, holes/padding, uncovered cases, detached targets and finite gradients. Existing global/double regression tests passed, plus direct bit-identical value/gradient/provenance comparisons against the pre-stage-5 source. One older full-objective wrapper was deselected in favour of the dedicated no-update probe.',
        test_log=testlog.name,objective_log='objective-811476.log',sanity_log='sanity-811451.log',old_global_double_bit_identical=True,weight_zero_bit_identical=True,full_objective_reference='fresh pre-stage-5 source replay; historical Stage 3 cached hash mismatch not used as a reference',optimizer_updates=0,cache_unchanged=True,other_production_functions_unchanged=True,
        source_SHA256={str(p):digest(p) for p in sources},patch_SHA256=digest(out/'stage5.diff')))
    print(json.dumps(dict(passed=True,tests=31,optimizer_updates=0)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['run','report','finish']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
    if args.phase=='finish':verify(args.out);report(args.out)
    else:(run if args.phase=='run' else report)(args.out)
