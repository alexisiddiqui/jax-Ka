"""Paired attribution contrasts and report for frozen prediction-side diagnostics."""
import argparse,json,os
from pathlib import Path
import numpy as np
from pkabench.runtime import atomic_json,require_compute
from stage4_predictions import bootstrap,METRICS

NAMES=['p6c-control','p6c-topkc026-s17','p6c-q03']
CLASSES=['abag_fv','abag_other','hetero','homo']
LABELS=dict(abag_fv='Ab/Ag whole Fv',abag_other='Ab/Ag other',hetero='hetero',homo='homo')


def read(p):return json.loads(p.read_text())
def f(x):return 'NA' if x is None else f'{x:.4f}'
def delta(r,mean=False):
    value=r['delta_mean' if mean else 'delta_median'];ci=r['ci95_mean' if mean else 'ci95_median'];return f'{value:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]'
def link(out,n):return f'[{n}]({out/n})'


def analyse(out,names,destination=None):
    models={n:read(out/f'{n}.json') for n in names};baseline=models['p6c-control']['records'];result={}
    def augmented(rows):
        return [dict(r,marginal_minus_interaction=(r['c_G_M4']-r['c_G_D4']) if r['c_G4'] is not None else None) for r in rows]
    for name,model in models.items():
        contrast=bootstrap(augmented(model['records']),augmented(baseline),fields=['marginal_minus_interaction']);result[name]={}
        for cls in CLASSES:
            m=model['summary'][cls]['metrics'];total=m['c_G4']['delta_mean'];marg=m['c_G_M_attributed4']['delta_mean'];inter=m['c_G_D_attributed4']['delta_mean']
            result[name][cls]=dict(dominance_contrast=contrast[cls]['metrics']['marginal_minus_interaction'],marginal_fraction_of_mean_gain=marg/total if m['c_G4']['ci95_mean'][0]>0 else None,interaction_fraction_of_mean_gain=inter/total if m['c_G4']['ci95_mean'][0]>0 else None)
            np.testing.assert_allclose(total,sum(m[k]['delta_mean'] for k in ['c_G_M4','c_G_D4','c_G_cross4']),atol=3e-5)
    atomic_json(destination or out/'attribution.json',dict(models=result,definition='Equal half-cross attribution A_M=c_G_M+cross/2, A_D=c_G_D+cross/2; dominance contrast = DeltaMean(A_M-A_D)=DeltaMean(c_G_M-c_G_D). Positive = larger marginal gain; negative = larger interaction gain. Fractions are descriptive ratios of mean gains, not median decompositions; omitted unless the mean total-gain CI is positive.',bootstrap_replicates=2000))
    print(json.dumps({n:{c:dict(contrast=v['dominance_contrast']['delta_mean'],ci=v['dominance_contrast']['ci95_mean'],marginal_share=v['marginal_fraction_of_mean_gain']) for c,v in rows.items()} for n,rows in result.items()}),flush=True)


def report(out,names):
    checks=read(out/'checks.json');assert checks['passed'];models={n:read(out/f'{n}.json') for n in names};base=models['p6c-control'];attribution=read(out/'attribution.json')['models'];short={'p6c-control':'control','p6c-topkc026-s17':'global top-k','p6c-q03':'q03'}
    def metric(n,c,k):return models[n]['summary'][c]['metrics'][k]
    L=['## Stage 4','',
       'Prediction-side marginal diagnostic for the three supplied, exported s17 pool-v6c checkpoints. No model training, optimizer update, new graph/store, GPU allocation, commit or push was performed. Coulson Slurm requests used exactly `--mem-per-cpu=2G`. The later double-centred checkpoint is not present and was not evaluated; the model-list interface supports adding it when available.','',
       '**Models and input fidelity.** Each model runs an unmasked, dropout-free FREE pass through its own exported encoder and aux_redge head. Shared graph loading is factored into the existing `infer.py`; global/double centring is shared with the stage-3 helper. No parallel copy of the loss or graph constructor was introduced. The pilot’s 12 control cases, spanning all classes and sizes, match the earlier frozen control grid logits with maximum absolute error '+f'{checks["control_cache_max_error"]:.3g}'+'. All three exports are checksum-verified; their common architecture permits sharing compiled functions without sharing parameter values.','',
       '| Model | Params SHA256 | Selected epoch | Seed | Regulariser |','|---|---|---:|---:|---|']
    for name in names:
        r=models[name];regulariser='none of the top-k/quartet terms' if name=='p6c-control' else 'global top-k, k=4, weight=0.26' if name=='p6c-topkc026-s17' else 'residue quartet weight=0.3' if name=='p6c-q03' else 'see exported protocol';L.append(f'| {name} | `{r["model_sha256"]}` | {r["selected_epoch"]} | {r["seed"]} | {regulariser} |')
    L+=['','All **783 pool-v6c PINDER validation records** are included: 67 whole Fvs, 45 other Ab/Ag, 466 hetero and 205 homo. This audit uses contact/dRSA targets and model logits; it does not require MaSIF surfaces. Each record uses the identical cap-64 topk_grid across models: active dRSA>0 first, then other free-RSA≥0.1 residues, salt 45989, CRC32(id), visit 1. H+L remain one side. Row/column refer to canonical side 0/1; the whole-Fv row side is H+L, while the other classes retain their canonical orientation. Per-record grid hashes are identical across checkpoints.','',
        '**Definitions and coverage.** G(S)=S−grandmean; D(S)=S−rowmean−colmean+grandmean; M(S)=G(S)−D(S). Marginal share is (||G(S)||²−||D(S)||²)/||G(S)||², with m_T defined the same way. Prediction matrices are raw logits, not sigmoid probabilities. The global projection uses the **production global loss and its masked, float32 target SVD**, k=4, excluding numerical null singular vectors. Projected energies are divided by ||G(S)||²; no historical prediction-energy floor is active in these records. The double credits use the production double-centred loss at k=4 and 5, skipping zero targets and rank<k exactly as stage 3. Ratios with zero prediction energy and constant-vector correlations are explicitly undefined rather than imputed.','',
        'For P(X)=U_G(T)^T X V_G(T), c_G=c_M+c_I+c_cross, where c_M=||P(M)||²/E_G, c_I=||P(D)||²/E_G and c_cross=2〈P(M),P(D)〉/E_G. The cross term is obtained by independent quadratic polarisation through the production projector. Maximum numerical decomposition error is '+str(checks['max_decomposition_error'])+'. M and D are orthogonal before projection; their projections need not be. Here interaction means the double-centred residual; it may still contain multiplicative propensity patterns. For attribution only, the signed cross term is split equally: A_M=c_M+cross/2, A_I=c_I+cross/2.','',
        'Intervals below are **paired, complex-bootstrap 95% CIs**, 2,000 replicates, with the same complex draws for all models and metrics within each class. Primary Δmedian means median(model)−median(control), not median of per-record differences; the latter is also saved. Each metric reports its paired finite-record N. These intervals describe validation-complex sampling for fixed selected checkpoints, not training-seed uncertainty. Intervals are nominal without multiplicity correction. Means are used separately for the additive energy decomposition because medians do not add.','',
        '**Prediction versus target marginal energy.**','',
        '| Class | N | Target m_T median | Control m_S | Global m_S | Global−control [95% CI] | q03 m_S | q03−control [95% CI] |','|---|---:|---:|---:|---:|---|---:|---|']
    for cls in CLASSES:
        a=metric('p6c-topkc026-s17',cls,'m_S');q=metric('p6c-q03',cls,'m_S');L.append(f'| {LABELS[cls]} | {base["summary"][cls]["records"]} | {f(metric("p6c-control",cls,"m_T")["median_model"])} | {f(a["median_control"])} | {f(a["median_model"])} | {delta(a)} | {f(q["median_model"])} | {delta(q)} |')
    L+=['','**Global-loss credit and its projected components (medians).** The component medians and their CIs are descriptive; they must not be summed to reconstruct a median total.','',
        '| Class | Model | c_G4 | c_M4 | c_I4 | Signed cross |','|---|---|---:|---:|---:|---:|']
    for cls in CLASSES:
        for name in names:L.append(f'| {LABELS[cls]} | {short.get(name,name)} | '+' | '.join(f(metric(name,cls,k)['median_model']) for k in ['c_G4','c_G_M4','c_G_D4','c_G_cross4'])+' |')
    L+=['','| Class | Model | Δmedian c_G [95% CI] | Δmedian c_M [95% CI] | Δmedian c_I [95% CI] | Δmedian cross [95% CI] |','|---|---|---|---|---|---|']
    for cls in CLASSES:
        for name in names[1:]:L.append(f'| {LABELS[cls]} | {short.get(name,name)} | '+' | '.join(delta(metric(name,cls,k)) for k in ['c_G4','c_G_M4','c_G_D4','c_G_cross4'])+' |')
    L+=['','**Additive mean changes — mechanism attribution.** These point changes add to the total. CI endpoints do not add; the paired bootstrap retains their dependence.','',
        '| Class | Model | Δmean c_G [95% CI] | Δmean c_M [95% CI] | Δmean c_I [95% CI] | Δmean cross [95% CI] |','|---|---|---|---|---|---|']
    for cls in CLASSES:
        for name in names[1:]:L.append(f'| {LABELS[cls]} | {short.get(name,name)} | '+' | '.join(delta(metric(name,cls,k),True) for k in ['c_G4','c_G_M4','c_G_D4','c_G_cross4'])+' |')
    L+=['','| Class | Model | Δmean A_M [95% CI] | Δmean A_I [95% CI] | Δmean(A_M−A_I) [95% CI] | A_M share of positive mean gain |','|---|---|---|---|---|---:|']
    for cls in CLASSES:
        for name in names[1:]:
            a=attribution[name][cls];share=a['marginal_fraction_of_mean_gain'];L.append(f'| {LABELS[cls]} | {short.get(name,name)} | {delta(metric(name,cls,"c_G_M_attributed4"),True)} | {delta(metric(name,cls,"c_G_D_attributed4"),True)} | {delta(a["dominance_contrast"],True)} | '+('NA' if share is None else f'{share:.1%}')+' |')
    L+=['','The share is a descriptive ratio of mean changes using equal half-cross attribution, not an estimated fraction of the median change. A positive dominance contrast indicates the marginal-attributed gain exceeds the interaction-attributed gain; a negative contrast indicates the reverse. Shares for non-positive or statistically unresolved total gains are omitted.','',
        '**Double-centred credit.** Eligibility is common across models: Fv 67/67 at k4/k5; other Ab/Ag 44/44; hetero 461/456; homo 205/205. All other records remain in the marginal and global-credit tables.','',
        '| Class | Model | N4 / N5 | c_D4 model / control | Δmedian c_D4 [95% CI] | c_D5 model / control | Δmedian c_D5 [95% CI] |','|---|---|---:|---|---|---|---|']
    for cls in CLASSES:
        for name in names[1:]:
            a=metric(name,cls,'c_D4');b=metric(name,cls,'c_D5');L.append(f'| {LABELS[cls]} | {short.get(name,name)} | {a["n"]}/{b["n"]} | {f(a["median_model"])} / {f(a["median_control"])} | {delta(a)} | {f(b["median_model"])} / {f(b["median_control"])} | {delta(b)} |')
    L+=['','**Marginal-centrality correlation.** Pearson correlation of row/column means of S with those of weighted crystal T; subtracting their grand means leaves Pearson correlation unchanged. This is weighted target centrality on the loss grid, not a reimplementation of the held-constant decoy gate. Spearman values and their bootstrap intervals are also saved.','',
        '| Class | Model | Row Pearson median | Δrow [95% CI] | Column Pearson median | Δcolumn [95% CI] |','|---|---|---:|---|---:|---|']
    for cls in CLASSES:
        for name in names:
            a=metric(name,cls,'rho_row');b=metric(name,cls,'rho_col');L.append(f'| {LABELS[cls]} | {short.get(name,name)} | {f(a["median_model"])} | {delta(a)} | {f(b["median_model"])} | {delta(b)} |')
    L+=['','**Verdict.** Prediction energy is largely marginal: the control’s class medians are 82–92%, versus target marginal shares of 13–18%. Global top-k raises c_G, but **m_S falls in every class and the D-part is not flat**. On mean-credit attribution, the marginal part still accounts for about 78% of the gain in whole Fvs, 81% in other Ab/Ag and 67% in hetero; homo is about 70% interaction-attributed instead. The dominance-contrast CIs support those class-specific directions. Thus there is substantial extra credit from higher marginal-projection credit in Ab/Ag/hetero, alongside increased interaction credit; it is not the proposed “m_S up, D-part flat” pattern. Global top-k also raises c_D at both k=4 and k=5 in all four classes, with positive median-difference CIs. q03 reduces marginal share and generally marginal credit, while raising the D-part measured against total G energy; its c_D median-change CIs include zero across all classes. q03 therefore shows a different redistribution, rather than the global arm’s broad rise in target-subspace credit. This diagnostic does not measure the ordering of native re-paired edges and cannot establish that marginal credit caused the reported −0.036 pairing result. The future double-centred model remains untested.','',
        '**Files, reuse and stop.** Per-record values, medians, mean changes and all CIs are contained in one JSON and one TSV per model:','']
    for name in names:L.append('- '+link(out,name+'.json')+'; '+link(out,name+'.tsv')+'.')
    L+=['','Shared artifacts: '+link(out,'attribution.json')+', '+link(out,'checks.json')+', '+link(out,'pilot.json')+', '+link(out,'run-models.json')+', '+link(out,'stage4.diff')+' and the Slurm logs. `stage4_predictions.py` accepts `--models name=/export ...`; matching checkpoint/grid results are reused. '+link(out,'add-double.sbatch')+' is prepared for the later model and was not submitted. No per-record files or token stores were created.','',
        'Six analytic/regression tests passed, including an independent SVD oracle, signed cross-term decomposition, pure marginal/interaction controls, padding, rank/zero-target coverage, stage-3 helper identity and paired-bootstrap arithmetic. Input checkpoint files and all production loss/training/loading modules remain unchanged. The earlier report bytes are preserved. Changes remain uncommitted; this task stops here.']
    destination=out.parent/'REPORT.md';before=(out/'REPORT-before.md').read_bytes();assert destination.read_bytes()==before;section='\n'.join(L)+'\n';(out/'REPORT-stage4.md').write_text(section)
    with destination.open('ab') as f_:f_.write(b'\n'+section.encode())
    assert destination.read_bytes()==before+b'\n'+section.encode();print(json.dumps(dict(report=str(destination),section_lines=len(L))))

DOUBLE='p6c-topkdk5c026-s17'
NAMES_B=[NAMES[0],NAMES[1],DOUBLE]


def analyse_b(out):
    """Reuse Stage 4 bootstrap/attribution, preserving the original artifacts."""
    destination=out/'stage4b'
    analyse(out,NAMES_B,destination/'attribution.json')
    double=read(out/f'{DOUBLE}.json');global_=read(out/f'{NAMES[1]}.json')
    atomic_json(destination/'comparisons.json',dict(model=DOUBLE,reference=NAMES[1],
        bootstrap_replicates=2000,summary=bootstrap(double['records'],global_['records'])))


def report_b(out):
    """Append the double-centred arm beside the unchanged global/control audit."""
    b=out/'stage4b';checks=read(b/'checks.json');assert checks['passed']
    models={n:read(out/f'{n}.json') for n in NAMES_B}
    attr=read(b/'attribution.json')['models'];comparisons=read(b/'comparisons.json')['summary']
    short={NAMES[0]:'control',NAMES[1]:'global k4',DOUBLE:'double k5'}
    def metric(n,c,k):return models[n]['summary'][c]['metrics'][k]
    L=['### Stage 4b — double-centred checkpoint','',
       'Evaluated the exported `pool6c-v1-50-asym50-topkdk5c026-w064-s17` checkpoint with the prepared `add-double.sbatch` (job 811333: 32 CPUs, 2G per CPU, no GPU; 36 seconds). All 783 validation complexes use the same grids and unmasked FREE inference as Stage 4. The three previous model results were reused byte-for-byte. No training or production-code changes.','',
       '| Model | Params SHA256 | Epoch | Seed | Auxiliary objective |',
       '|---|---|---:|---:|---|']
    for n in NAMES_B:
        r=models[n];objective='none' if n==NAMES[0] else 'global, k=4, weight=0.26' if n==NAMES[1] else 'double, k=5, weight=0.26'
        L.append(f'| {short[n]} | `{r["model_sha256"]}` | {r["selected_epoch"]} | {r["seed"]} | {objective} |')
    L+=['','Definitions, finite-record eligibility and paired complex-bootstrap procedure are unchanged (2,000 draws; Δmedian = difference of class medians). Every interval below is a 95% CI. This compares selected checkpoints, not training seeds; the global/double arms also differ in k and selected epoch.','',
        '**Marginal energy share.**','',
        '| Class | N | Target m_T | Control m_S | Global m_S | Double m_S | Global−control [CI] | Double−control [CI] |',
        '|---|---:|---:|---:|---:|---:|---|---|']
    for c in CLASSES:
        g=metric(NAMES[1],c,'m_S');d=metric(DOUBLE,c,'m_S')
        L.append(f'| {LABELS[c]} | {models[DOUBLE]["summary"][c]["records"]} | {f(metric(DOUBLE,c,"m_T")["median_model"])} | {f(d["median_control"])} | {f(g["median_model"])} | {f(d["median_model"])} | {delta(g)} | {delta(d)} |')
    L+=['','**Global credit and components.** Component medians do not add; mean changes below do. c_M and c_I use the old global target projector and total G(S) energy denominator, even for the double-trained model.','',
        '| Class | Model | c_G4 | c_M4 | c_I4 | Signed cross |',
        '|---|---|---:|---:|---:|---:|']
    for c in CLASSES:
        for n in NAMES_B:L.append(f'| {LABELS[c]} | {short[n]} | '+' | '.join(f(metric(n,c,k)['median_model']) for k in ['c_G4','c_G_M4','c_G_D4','c_G_cross4'])+' |')
    for mean in [False,True]:
        label='Δmean' if mean else 'Δmedian'
        L+=['',f'| Class | Model vs control | {label} c_G [CI] | {label} c_M [CI] | {label} c_I [CI] | {label} cross [CI] |','|---|---|---|---|---|---|']
        for c in CLASSES:
            for n in NAMES_B[1:]:L.append(f'| {LABELS[c]} | {short[n]} | '+' | '.join(delta(metric(n,c,k),mean) for k in ['c_G4','c_G_M4','c_G_D4','c_G_cross4'])+' |')
    L+=['','Equal half-cross attribution (A_M=c_M+cross/2, A_I=c_I+cross/2), as in Stage 4. Gain shares are descriptive ratios of mean changes and are omitted when the mean-total-gain CI includes zero.','',
        '| Class | Model vs control | Δmean A_M [CI] | Δmean A_I [CI] | Δmean(A_M−A_I) [CI] | A_M share of positive mean gain |',
        '|---|---|---|---|---|---:|']
    for c in CLASSES:
        for n in NAMES_B[1:]:
            a=attr[n][c];share=a['marginal_fraction_of_mean_gain']
            L.append(f'| {LABELS[c]} | {short[n]} | {delta(metric(n,c,"c_G_M_attributed4"),True)} | {delta(metric(n,c,"c_G_D_attributed4"),True)} | {delta(a["dominance_contrast"],True)} | '+('NA' if share is None else f'{share:.1%}')+' |')
    L+=['','**Double-centred credit.** Coverage remains identical across models.','',
        '| Class | Model | N4 / N5 | c_D4 model / control | Δmedian c_D4 [CI] | c_D5 model / control | Δmedian c_D5 [CI] |',
        '|---|---|---:|---|---|---|---|']
    for c in CLASSES:
        for n in NAMES_B[1:]:
            a=metric(n,c,'c_D4');d=metric(n,c,'c_D5')
            L.append(f'| {LABELS[c]} | {short[n]} | {a["n"]}/{d["n"]} | {f(a["median_model"])} / {f(a["median_control"])} | {delta(a)} | {f(d["median_model"])} / {f(d["median_control"])} | {delta(d)} |')
    L+=['','**Centrality correlation.** Pearson of raw-logit row/column means with target means.','',
        '| Class | Model | Row median | Δrow vs control [CI] | Column median | Δcolumn vs control [CI] |',
        '|---|---|---:|---|---:|---|']
    for c in CLASSES:
        for n in NAMES_B:
            a=metric(n,c,'rho_row');d=metric(n,c,'rho_col')
            L.append(f'| {LABELS[c]} | {short[n]} | {f(a["median_model"])} | {delta(a)} | {f(d["median_model"])} | {delta(d)} |')
    L+=['','**Direct double−global paired comparisons (Δmedian [CI]).**','',
        '| Class | m_S | c_D4 | c_D5 | Row correlation | Column correlation |',
        '|---|---|---|---|---|---|']
    for c in CLASSES:L.append(f'| {LABELS[c]} | '+' | '.join(delta(comparisons[c]['metrics'][k]) for k in ['m_S','c_D4','c_D5','rho_row','rho_col'])+' |')
    L+=['',
        '**Verdict: double centring removes additive marginal credit from the auxiliary objective, but this checkpoint does not deliver higher c_D without more marginal dominance.** Both c_D4 and c_D5 rise versus control in every class (all median-difference CIs above zero), while m_S also rises in every class to 96.4–99.6%, above both control and global top-k. Whole-Fv row-centrality correlation rises versus control; the other row/column changes are mostly unresolved, with hetero row correlation falling. Thus centrality correlation does not rise uniformly, but the requested “without raising marginal share or centrality correlation” criterion fails. The old global-projector D-part credit actually falls versus control in every class: higher c_D measures better alignment of the much smaller D(S) residual, not a larger interaction share of the raw prediction. Marginal terms remain in raw logits and can still earn credit under the old global diagnostic; the double objective is invariant to them rather than penalising them. This is no evidence that edge pairing or re-pairing accuracy improved.','',
        'New per-record outputs: '+link(out,DOUBLE+'.json')+' and '+link(out,DOUBLE+'.tsv')+'. Paired global comparison: '+link(b,'comparisons.json')+'; attribution: '+link(b,'attribution.json')+'; validation: '+link(b,'checks.json')+'; changes: '+link(b,'stage4b.diff')+'. Input checkpoints, old model result files and production modules are unchanged. Historical Stage 4 text is preserved; this subsection supersedes its pending-double statements. Changes remain uncommitted. Stop.']
    before=(b/'REPORT-before.md').read_bytes();destination=out.parent/'REPORT.md';assert destination.read_bytes()==before
    section='\n'.join(L)+'\n';(b/'REPORT-stage4b.md').write_text(section)
    with destination.open('ab') as stream:stream.write(b'\n'+section.encode())
    assert destination.read_bytes()==before+b'\n'+section.encode()
    print(json.dumps(dict(report=str(destination),section_lines=len(L))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['analyse','report','analyse-b','report-b']);p.add_argument('--out',required=True);p.add_argument('--names',nargs='+',default=NAMES);a=p.parse_args()
    if a.phase.startswith('analyse'):
        require_compute(threads=int(os.environ['SLURM_CPUS_PER_TASK']),allow_comp1400=True)
        if a.phase=='analyse-b':analyse_b(Path(a.out))
        else:analyse(Path(a.out),a.names)
    elif a.phase=='report-b':report_b(Path(a.out))
    else:report(Path(a.out),a.names)
