"""Append the verified training-spectrum audit and double-centred-loss report."""
import argparse,json
from pathlib import Path


def read(p):return json.loads(p.read_text())
def f(x):return 'NA' if x is None else f'{x:.3f}'
def iq(x):return 'NA' if x is None else f'{x[1]:.3f} [{x[0]:.3f}, {x[2]:.3f}]'
def link(out,n):return f'[{n}]({out/n})'


def main(out):
    x=read(out/'spectra-summary.json');checks=read(out/'checks.json');assert checks['passed'];groups=x['groups'];classes=['abag_all','abag_fv','abag_other','hetero','homo'];names=dict(abag_all='Ab/Ag all',abag_fv='Ab/Ag whole Fv',abag_other='Ab/Ag other',hetero='hetero',homo='homo')
    def row(cls,mode='cap64',cohort='half',tertile='all'):return next(r for r in groups if (r['cls'],r['mode'],r['cohort'],r['tertile'])==(cls,mode,cohort,tertile))
    L=['## Stage 3','',
       'Implemented `BRIEF-stage3.md`: training-only spectra and an opt-in double-centred top-k loss in the existing production modules. No model was trained, no optimizer update was made, no GPU was requested, and no release/store was rebuilt. Numerical work ran on Coulson Slurm with exactly `--mem-per-cpu=2G`. Earlier uncommitted changes remain in place.', '',
       '**Step A — inputs and definitions.** The exact pool-v6c manifest selection `split=train, min_fraction≤0.5` contains 14,117 records. The cheap all-training extension covers all 28,270 records. These are crystal contact/dRSA targets, so the 225 training whole-Fv records are usable here independently of the missing joint MaSIF meshes discussed above. All 64 final spectrum shards are complete; no targets are non-finite or excluded by SVD failures. LAPACK `gesvd` supplied 23 fallback decompositions after `gesdd` convergence failures.','',
       'T is built with the frozen pre-stage-3 `topk_grid`: active dRSA>0 residues first, then other free-RSA≥0.1 residues; H+L on one logical side, cap 64 per side, salt 45989 and CRC32(id), first visit=1. This is the arm’s first-epoch grid: seed 17 affects the training recipe but does not enter this independent per-record sampling stream. All canonical production nodes are active before hotspot masking; the loss uses the unmasked free pass. Uncapped targets include the complete same eligible sets. T retains its exact float32 values; the spectral audit computes G and D in float64 after removing padded rows/columns. The frozen source copy and hashes are under `stage3/before/` and `before-pins.json`.','',
       'G=T−grandmean; D=T−rowmean−colmean+grandmean. Marginal energy fraction is (||G||²−||D||²)/||G||², using their orthogonal rectangular-grid decomposition. Energy participation ratio is (Σσ²)²/Σσ⁴; the alternative singular-value PR=(Σσ)²/Σσ² is also saved. k90 is the first k reaching 90% of D’s energy. Numerical zero uses energy≤10⁻¹²×real-pair count; rank uses σ>max(10⁻⁶σ₁,10⁻⁸), matching the loss thresholds. All bracketed ranges in the spectrum tables are **IQRs**, not confidence intervals.','',
       '**Class summaries.** Coverage is the fraction of all records in that row surviving the proposed double-centred k=5 zero/rank checks. Nonzero D counts identify target degeneracy separately.','',
       '| Fraction | Grid | Class | N / nonzero D | Marginal fraction median [IQR] | D k90 median [IQR] | D energy PR median [IQR] | G energy at k4 | D energy at k4 / k5 | k5 coverage |','|---|---|---|---:|---|---|---|---:|---|---:|']
    for cohort in ['half','all']:
        for mode in ['cap64','uncapped']:
            for cls in classes:
                r=row(cls,mode,cohort);L.append(f'| {"0.5" if cohort=="half" else "1.0"} | {mode} | {names[cls]} | {r["n"]}/{r["D_nonzero"]} | {iq(r["marginal_fraction"])} | {iq(r["k90"])} | {iq(r["D_energy_PR"])} | {f(r["G_cumulative"][3][1])} | {f(r["D_cumulative"][3][1])} / {f(r["D_cumulative"][4][1])} | {r["covered_at_k"]["5"]:.3%} |')
    L+=['','**Interface-size tertiles (training fraction 0.5).** Size is the number of unique residues incident to T>0 in the uncapped grid, summed across the two sides. Tertiles are defined within class/cohort with tied sizes kept together; each row retains its actual N. `spectra-summary.json` includes all-training tertiles as well.','',
        '| Grid | Class | Size group / cut points | N | Marginal fraction [IQR] | D k90 [IQR] | D energy PR [IQR] |','|---|---|---|---:|---|---|---|']
    for mode in ['cap64','uncapped']:
        for cls in classes:
            for tertile in ['small','medium','large']:
                r=row(cls,mode,tertile=tertile);b=r['interface_tertile_boundaries'];L.append(f'| {mode} | {names[cls]} | {tertile}; cuts {b[0]:.2f}, {b[1]:.2f} | {r["n"]} | {iq(r["marginal_fraction"])} | {iq(r["k90"])} | {iq(r["D_energy_PR"])} |')
    L+=['','**Cumulative energy k=1…16.** Cells give median G / D energy fractions for the exact training half. Every class, tertile, grid and both training fractions, including quartiles at each k, is in '+link(out,'spectra-curves.tsv')+'.','']
    for mode in ['cap64','uncapped']:
        L += [f'{mode}:','', '| k | Ab/Ag all G/D | Whole Fv G/D | Other Ab/Ag G/D | Hetero G/D | Homo G/D |','|---:|---|---|---|---|---|']
        for k in range(16):L.append(f'| {k+1} | '+' | '.join(f(row(cls,mode)['G_cumulative'][k][1])+'/'+f(row(cls,mode)['D_cumulative'][k][1]) for cls in classes)+' |')
        L.append('')
    L+=['**Principal-angle overlap with marginal directions.** For r=rowmean(T)−grandmean and c=colmean(T)−grandmean, the marginal matrix is M=r1ᵀ+1cᵀ. The left comparison span is orth([r,1]), right orth([c,1]). Angles are between these spans and the non-null top-min(4,rank(G)) singular spaces of G; arbitrary null singular vectors are excluded. The overlap fraction is Σcos²(angle)/number of retained G vectors. The two-sided column is ||U_G4ᵀ M V_G4||²/||M||², measuring how much actual marginal-matrix energy those spaces capture.','',
        '| Grid | Class | Left angles 1 / 2, degrees (medians) | Right angles 1 / 2, degrees (medians) | Left / right overlap fractions | Marginal M energy captured [IQR] |','|---|---|---|---|---|---|']
    for mode in ['cap64','uncapped']:
        for cls in classes:
            r=row(cls,mode);L.append(f'| {mode} | {names[cls]} | {f(r["left_angle_1"][1])} / {f(r["left_angle_2"][1])} | {f(r["right_angle_1"][1])} / {f(r["right_angle_2"][1])} | {f(r["left_overlap_fraction"][1])} / {f(r["right_overlap_fraction"][1])} | {iq(r["marginal_energy_captured_by_G4"])} |')
    L+=['','The capped-half median marginal fraction is 16.5% for whole Fv, 13.3% for hetero and 12.7% for homo; uncapping reduces it further. The angle table shows a marginal-related direction close to the current top-4 spaces, with the other direction much farther away. This supports removing an available marginal contribution, but **does not support the literal claim that most target energy or most top-4 directions are marginals**. Spectra alone do not identify the cause of the reported pairing loss. Double centring guarantees invariance to additive a_i+b_j terms; it does not exclude multiplicative propensity patterns or fix the free k×k coefficient matrix within the allowed subspaces.','',
        '**Recommended k and s17 flags.** Use one common **k=5**, the nearest integer to median capped k90 in the exact training-half hetero+homo population. Median k90 is 4 in both Ab/Ag and hetero, and 6 in homo; k=5 is a pooled compromise, not a validation-tuned optimum. There is no material Ab/Ag–hetero difference, so no `--edge-topk-k-abag` option was added. The default k remains 4 and default centring remains global to preserve existing runs; k=5/double require explicit flags. Larger k admits a larger subspace and can also skip more low-rank records. At k=5, coverage is 97.31% in hetero+homo and 98.74% in Ab/Ag in the training half.','',
        '```text','--edge-topk-weight 0.26 --edge-topk-target crystal --edge-topk-centre double --edge-topk-k 5 --edge-topk-cap 64','```','',
        'Use the unchanged fraction-0.5, width-64, seed-17 asym50 recipe with both quartet weights zero. Full command: '+link(out,'s17-double-command.sh')+' (prepared only, not submitted). Weight 0.26 is retained for the controlled comparison; the old global-loss 5% gradient-budget calibration is not claimed for this new loss.','',
        '**Step B — implementation.** `production_residue.topk_energy_loss` retains the old global path byte-for-byte at the numerical-operation level. The opt-in double path centres both free logits and detached targets on the same valid entries, takes only the target SVD, and applies the requested energy quotient. Numerically zero/non-finite targets and rank<k records are uncovered; the average uses only covered records. Empty masked rows/columns stay zero. Production masks are Cartesian rectangles, using direct masked row/column/grand means. Masks with holes use the exact masked additive least-squares projection, since a single row/column-mean subtraction on irregular masks is not additive-invariant. A batch-level conditional keeps that fallback off the normal production path. The centred target is detached again before SVD to keep degenerate target derivatives out of the gradient graph.','',
        'The double quotient uses ||S_c||² directly for nonzero prediction energy, preserving scale invariance; zero prediction energy extends to finite loss 1. The global energy floor remains unchanged. CLI, engine call and active-loss provenance record `centre=global|double`; no architecture, node-term logit heads, grid fields, sampler, side code or visit stream changed. `production_loading.py` is unchanged from its pre-stage-3 snapshot.','',
        '**Equality qualification.** With the specified formula, S=T_c gives loss 1−Σ_{i≤k}σ_i²/Σ_iσ_i² when rank(T_c)>k. It gives covered zero loss when k equals the numerical target rank; rank<k is uncovered as requested. Tests check equality at the covered rank, the unavoidable rank tail, and the rank<k skip. No alternative normalisation was introduced to force an inconsistent zero.','',
        '**Validation.** '+checks['test_summary']+' The six-case full-objective replay (plain/zero-weight fields, crystal and bound targets at k=1/4) is bit-identical to the frozen pre-stage-3 source for loss, auxiliary outputs and every gradient. Default and explicit global also agree exactly. The active double full objective and all parameter gradients are finite and differ from the zero-weight objective. Tests cover additive row/column shifts, positive/negative scaling, independent masked least-squares agreement, detached targets, padding, invalid lanes, zero/non-finite/low-rank targets, provenance, H+L side semantics and legacy non-Ab/Ag/nanobody parity. The side-reference tests use the immutable d2c7f82 source export because compute nodes lack Git. No optimizer updates were made.','',
        '**Files and review.**','',
        '- Production edits: `src/pkatrain/production_residue.py` (`topk_double_centre`, `topk_energy_loss`, `topk_terms`, `topk_provenance`); `src/pkatrain/production_train.py` (`AuxEngine.__init__`, `train`, `main` flag/provenance plumbing).',
        '- New scripts: `experiments/4_backbone/scripts/edge-spectral/v1/stage3_spectra.py`, `stage3_summarise.py`, `stage3_report.py`, `stage3_verify.py`.',
        '- New tests: `tests/test_edge_spectral_stage3.py`, `tests/stage3_objective_probe.py`.',
        '- Data and audit: '+link(out,'spectra-summary.json')+', '+link(out,'spectra-curves.tsv')+', `spectra-000.json`…`spectra-063.json`, frozen `before/`, `before-pins.json`, objective JSONs and Slurm/test logs. Initial spectrum outputs are retained in `spectra-initial/` for comparison.',
        '- Review/validation: '+link(out,'stage3.diff')+', '+link(out,'checks.json')+', '+link(out,'cli-help.txt')+'.','',
        '**Proposed commit message:** `Add double-centred edge top-k loss and training spectrum diagnostics`','',
        'Earlier report bytes and prior uncommitted work are preserved. All changes remain uncommitted. This task stops here.']
    section='\n'.join(L)+'\n';destination=out.parent/'REPORT.md';before=(out/'REPORT-before.md').read_bytes();assert destination.read_bytes()==before
    (out/'REPORT-stage3.md').write_text(section)
    with destination.open('ab') as f_:f_.write(b'\n'+section.encode())
    assert destination.read_bytes()==before+b'\n'+section.encode();print(json.dumps(dict(report=str(destination),section_lines=len(L))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();main(Path(a.out))
