"""Append the amended stage-1b report after successful verification."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from diagnose import read,ROOT
from pkatrain.production_residue import ResidueTable


def f(x):return 'NA' if x is None else f'{x:.4f}'
def effect(x):return f"{x['difference']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"
def link(out,name):return f'[{name}]({out/name})'


def main(root,out,destination):
    root,out,destination=Path(root),Path(out),Path(destination);checks=read(out/'checks.json');assert checks['passed']
    fidelity=read(out/'fidelity.json');vertex=read(out/'vertex.json');centres=read(out/'residue-centred.json');score=read(out/'teacher-score.json');ridge=read(out/'centred-ridge.json');gradient=read(out/'gradient-calibration-joint.json');cost=read(out/'cost-estimate.json')
    with (out/'fidelity-per-dimension.tsv').open('w') as handle:
        w=csv.writer(handle,delimiter='\t');w.writerow(['unit','split','dimension','RMSE','cached_SD','RMSE_over_SD'])
        rows=[dict(v,id='overall/'+k,split=k) for k,v in fidelity['overall'].items()]+fidelity['units']
        for row in rows:
            for dim in range(80):w.writerow([row['id'],row['split'],dim,row['RMSE_per_dim'][dim],row['SD_per_dim'][dim],row['RMSE_over_SD_per_dim'][dim]])
    with (out/'fidelity-per-unit.tsv').open('w') as handle:
        w=csv.writer(handle,delimiter='\t');w.writerow(['unit','split','vertices','overall_RMSE','median_RMSE_over_SD','min_relative','max_relative'])
        for r in fidelity['units']:w.writerow([r['id'],r['split'],r['vertices'],np.sqrt(np.mean(np.square(r['RMSE_per_dim']))),np.median(r['RMSE_over_SD_per_dim']),min(r['RMSE_over_SD_per_dim']),max(r['RMSE_over_SD_per_dim'])])
    with (out/'vertex-per-complex.tsv').open('w') as handle:
        w=csv.writer(handle,delimiter='\t');names=['straight_flipped','flipped_straight','symmetrised','straight_straight','flipped_flipped'];w.writerow(['id','radius_A','positive_pairs',*names])
        for r in vertex['records']:w.writerow([r['id'],r['radius'],r['positives'],*[r['auc'][k] for k in names]])
    with (out/'ridge-per-dimension.tsv').open('w') as handle:
        w=csv.writer(handle,delimiter='\t');w.writerow(['cohort','probe','orientation','dimension','R2'])
        for scope,arms in ridge['metrics'].items():
            for name,result in arms.items():
                for i,orientation in enumerate(['straight','flipped']):
                    for dim,value in enumerate(result['R2_per_dim'][i]):w.writerow([scope,name,orientation,dim,value])
    table=ResidueTable(ROOT/'runtime')
    with (out/'centres.tsv').open('w') as handle,np.load(out/'residue-centred.npz') as arrays:
        w=csv.writer(handle,delimiter='\t');w.writerow(['id','split','residue_index','side','mesh_vertex_index','centre_owner_residue','centroid_to_centre_A'])
        for row in centres['records']:
            k=row['key'];vertex_idx=arrays[f'{k}/vertex'];distance=arrays[f'{k}/distance'];owner=arrays[f'{k}/centre_owner'];r=table.row(row['id'])
            for i in np.flatnonzero(vertex_idx>=0):w.writerow([row['id'],row['split'],i,r['side'][i],vertex_idx[i],owner[i],distance[i]])
    author=Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/anm-pilot-v1/masif-audit-v1/udocker/containers/173f10be-8d47-37f2-b2f9-f938b633dc14/ROOT/masif/source/masif_modules')
    original=Path('/home/coulson/oc/lina4225/_runtime/jax-Ka/anm-pilot-v1/masif-paper-runtime-v1/original/source/masif_modules')
    repo=Path('/home/coulson/oc/lina4225/jax-Ka-spectral')
    L=['## Stage 1b','',
       'This section follows the twice-amended step 2 in `BRIEF-stage1b.md` and supersedes the earlier residue-mean verdict for the user’s intended target. '+
       '**One residue-centred patch is an existing descriptor lookup at one vertex.** No mean, medoid or best-pair target was used. '+
       'No MATLAB, patch extraction, MSMS or APBS was run for this task; no stage-3 head, neural training, commit or push was started. '+
       'All numerical jobs ran on Coulson Slurm CPUs with exactly `--mem-per-cpu=2G`; the `oc` allocations requested CPUs only, no GPU resources.', '',
       '**Step 1 — pipeline sanity.**','',
       'Regeneration fidelity compares the stage-1 paired-array STRAIGHT outputs with the frozen straight cache, using all 90 validation partner units and 492 training partner units. '+
       'Per-dimension SD is measured in the cached descriptors, with vertices as observations.', '',
       '| Split | Units | Vertices | Overall descriptor RMSE | Median RMSE / dimension SD | Dimension-ratio range |',
       '|---|---:|---:|---:|---:|---:|']
    for split in ['val','train','all']:
        r=fidelity['overall'][split];n=sum(x['split']==split for x in fidelity['units']) if split!='all' else len(fidelity['units']);rat=r['RMSE_over_SD_per_dim']
        L.append(f"| {split} | {n} | {r['vertices']:,} | {r['RMSE']:.6f} | {r['median_relative_RMSE']:.2%} | {min(rat):.2%}–{max(rat):.2%} |")
    L+=['','Every unit’s RMSE/SD summary is in '+link(out,'fidelity-per-unit.tsv')+'; all 80 dimensions, per unit and overall, are in '+link(out,'fidelity-per-dimension.tsv')+'.', '',
        'Author-code verification found **no feature-order, rescaling or flip mismatch**. '+
        f"The cache stores `[shape_index, hbond, normalised_electrostatics, hydrophobicity/4.5]` ([bridge]({repo/'benchmarks/masif_paper_bridge.py'}:249)). "+
        f"The author packs `[shape_index, DDC, hbond, electrostatics, hydrophobicity]` ([compute_input_feat.py]({original/'compute_input_feat.py'}:47)); "+
        f"it divides hydrophobicity by 4.5 ([extract_features.py]({original/'extract_features.py'}:94)) and clips potential to ±3 before dividing by 3 "+
        f"([extract_features.py]({original/'extract_features.py'}:120)). Thus the replay’s ×3 / ×4.5 reconstructs the same normalised inputs, including clipped potential endpoints. "+
        f"The author negates every binder feature except hydrophobicity and uses `2π−theta` ([train_ppi_search.py]({author/'train_ppi_search.py'}:44)); orientations.py does the same.", '',
        'Vertex positives are bound cross-unit centres separated by ≤1.0 or ≤1.5 Å. Negatives are an equal number of uniform cross-unit vertex pairs, rejecting pairs inside that radius, with fixed per-complex seeds. '+
        'All 45 complexes have positives at both radii. Scores are negative descriptor distance; symmetric averages the two straight/flipped directions. '+
        'These are unfiltered Ab/Ag vertex pairs, not the author’s shape-complementarity-selected benchmark.', '',
        '| Radius | Positive / negative pairs | SF pooled / macro AUROC | FS pooled / macro | Symmetric pooled / macro | SS pooled / macro | FF pooled / macro |',
        '|---|---:|---|---|---|---|---|']
    for radius,r in vertex['summary'].items():
        values=[f"{f(r['pooled_auc'][k])} / {f(r['macro_auc'][k])}" for k in names]
        L.append(f"| {radius} Å | {r['positives']:,} each | "+' | '.join(values)+' |')
    L+=['','All per-complex AUROCs and pair counts are in '+link(out,'vertex-per-complex.tsv')+'. '+
        'No published numerical patch ROC was recovered from the locally available container README/comparison files; no number is inferred from memory. '+
        'The author README describes caching pairs selected by shape complementarity, so this unfiltered Ab/Ag task would not be a direct reproduction of that reported benchmark.', '',
        '**Step-1 decision: pass.** Fidelity error is small relative to descriptor variation, and complementary orientations clearly outperform straight/straight and flipped/flipped controls. '+
        'The earlier residue-level null cannot be attributed to a broken flip or feature rescaling.', '',
        '**Step 2 — residue-centred lookup and scoring.**','',
        'For each eligible residue (free RSA≥0.1), the centre is the nearest vertex on its own cached partner surface to the deposited heavy-atom side-chain centroid beyond CB; Gly uses CA and Ala uses CB. '+
        'Coordinates come from the same canonical prepared structure and are checked against the token residue identities. Exact vertex-distance ties use the lowest vertex ID. '+
        'Straight and flipped descriptors are taken from that **same vertex**, using the existing stage-1 arrays. No averaging or owner-based restriction is imposed; no maximum-distance exclusion was added.', '',
        '| Split | Records | Eligible / valid centres | Missing | Distance median / p90 / p95 / p99 / max (Å) | Centre owned by the same residue |',
        '|---|---:|---:|---:|---|---:|']
    for split,r in centres['summary'].items():
        dist=r['distance_A'];values=' / '.join(f'{dist[k]:.3f}' for k in ['median','p90','p95','p99','max'])
        L.append(f"| {split} | {r['records']} | {r['surface']:,} / {r['lookups']:,} | {r['missing']} | {values} | {r['same_owner_fraction']:.2%} |")
    L+=['','There are no missing-centroid or missing-centre drops in either split. All 83,393 lookups were checked against the original paired arrays, and all 11,593 validation centre distances were independently checked. '+
        'Individual selections are in '+link(out,'centres.tsv')+'; packed targets, coordinates and vertex indices are in '+link(out,'residue-centred.npz')+'.', '',
        'Teacher `D(i,j)=(||s_i−f_j||+||s_j−f_i||)/2`; score=−D. The second form double-centres each native or decoy unit-pair distance matrix. '+
        'The matched control permutes paired `(s,f)` targets within each record/unit, residue type and exposure bin `[0.1,0.25), [0.25,0.5), [0.5,0.75), [0.75,∞)`. '+
        'A seeded cyclic derangement moves every non-singleton bin; singleton bins remain unchanged. This preserves unit role, type and exposure bins. '+
        f"It moves {sum(r['moved'] for r in score['matched_shuffle'])}/{sum(r['residues'] for r in score['matched_shuffle'])} validation residues. "+
        'Type+RSA is the ridge baseline fitted on the same residue-centred training targets. Both raw and double-centred baseline scores are shown.', '',
        'Contacts now use **soft(d)>0.5**, equivalent to `d<4+3 ln(2)=6.0794 Å`. Within-anchor candidate pools retain the historical distance≤10 Å interface eligibility, with this stricter positive label. '+
        'Each arm uses identical native pairs, contact-anchor samples and partner draws; the p6c pool score is its historical mean sigmoid logit. '+
        'The 33-record cohort excludes the detected union of MaSIF training/test-list overlaps as above. Missing reference sequences remain unresolved. '+
        'This stricter contact definition and four newly mapped residues mean these contact numbers should not be compared directly with stage 1’s 10 Å/mean-target table.', '',
        '| Cohort / scorer | Records | Pairs | Contact AUROC | AP | Within AUROC | Swap = Ab/Ag swap | Wrong antibody |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for scope,label in [('all','all'),('without_detected_overlap','overlap excluded')]:
        for name in ['teacher','teacher_dc','shuffle','shuffle_dc','type+RSA','type+RSA_dc','p6c-control']:
            r=score['metrics'][scope][name];L.append(f"| {label} / {name} | {r['records']} | {r['pairs']:,} | "+' | '.join(f(r[k]) for k in ['contact_auroc','contact_ap','within_anchor_auroc','swap','wrong_antibody'])+' |')
    L+=['','Whole-surface wrong-antibody means are unchanged by residue permutations, so raw teacher and matched shuffle are necessarily equal on that construction. '+
        'Double-centred matrices have whole-surface mean zero, making that control algebraically 0.5; those entries carry no partner-ranking evidence. '+
        'There remains no MaSIF whole-Fv coverage (0/67); this gate is restricted to the covered other-Ab/Ag cohort.', '',
        'Paired 95% bootstrap intervals below resample **complexes**, not pairs/anchors/decoys (2,000 replicates; same multiplicities in every arm). '+
        'Pooled contact AUROC and AP are recomputed exactly under each complex multiplicity, including score ties; anchor/decoy metrics retain their historical observation weighting. '+
        'Intervals are nominal, without multiplicity correction. Swap and Ab/Ag swap coincide here.', '',
        '| Cohort / teacher / metric | Teacher − matched shuffle [95% CI] | Teacher − p6c [95% CI] | Teacher − type+RSA [95% CI] |',
        '|---|---|---|---|']
    for scope,label in [('all','all'),('without_detected_overlap','overlap excluded')]:
        for name in ['teacher','teacher_dc']:
            cs=score['comparisons'][scope][name];sh='shuffle_dc' if name.endswith('_dc') else 'shuffle';base='type+RSA_dc' if name.endswith('_dc') else 'type+RSA'
            for metric in ['contact_auroc','contact_ap','within_anchor_auroc','swap','wrong_antibody']:
                L.append(f'| {label} / {name} / {metric} | '+ ' | '.join(effect(cs[control][metric]) for control in [sh,'p6c-control',base])+' |')
    L+=['','**Step-2 decision: pass the specified matched-shuffle gate.** On the 33-record cohort, raw teacher improves within-anchor AUROC by '+
        effect(score['comparisons']['without_detected_overlap']['teacher']['shuffle']['within_anchor_auroc'])+' and swap by '+
        effect(score['comparisons']['without_detected_overlap']['teacher']['shuffle']['swap'])+'. '+
        'Double centring improves those margins to '+effect(score['comparisons']['without_detected_overlap']['teacher_dc']['shuffle_dc']['within_anchor_auroc'])+' and '+
        effect(score['comparisons']['without_detected_overlap']['teacher_dc']['shuffle_dc']['swap'])+', respectively. '+
        'Both forms beat their type+RSA baseline on within-anchor ranking with positive CIs. Double-centred swap does **not** establish a gain over type+RSA or p6c, and within-anchor accuracy remains substantially below p6c. '+
        'This supports evaluating the intended target on new classes/whole Fvs; it does not establish that distilling it will improve a model. Full metrics, all CI comparisons and per-complex statistics: '+link(out,'teacher-score.json')+'.', '',
        '**Frozen linear probes of the actual one-patch target.**','',
        f"Training uses {ridge['train_records']} records / {ridge['train_targets']:,} valid surface-residue targets, one paired target per token. "+
        'The stage-1 protocol is retained: ridge α=0.001, training feature mean/SD, unpenalised intercept, no validation tuning. '+
        'There is now no within-residue patch-spread ceiling. These R² values assess this target and frozen linear readout; they are not the earlier residue-mean task.', '',
        '| Cohort / probe | Residues | R² straight / flipped | Cosine straight / flipped |','|---|---:|---|---|']
    for scope,label in [('all','all'),('without_detected_overlap','overlap excluded')]:
        for name,r in ridge['metrics'][scope].items():L.append(f"| {label} / {name} | {r['residues']:,} | "+' / '.join(f(x) for x in r['mean_R2'])+' | '+' / '.join(f(x) for x in r['mean_cosine'])+' |')
    L+=['',link(out,'ridge-per-dimension.tsv')+' contains all 80 dimensions, both orientations and both cohorts; '+link(out,'centred-ridge-weights.npz')+' contains the fitted probes.', '',
        '**Step 4 — corrected spectral objective and measured weight.**','',
        'The target is now centred using its own mean over the same real-pair mask as the free prediction: `S←mask·(S−mean_real(S))`, `T←mask·(T−mean_real(T))`. '+
        'Only the detached, centred T is decomposed. The free pass remains unmasked. Grid selection now includes every active dRSA>0 residue first, even if free RSA<0.1; if over cap it samples among these, otherwise fills with other surface residues. '+
        'Sampling remains deterministic per `(id,visit)` on the independent stream; H+L remain one side. '+
        'The zero-weight path is unchanged. The loss is still sign/scale invariant and rewards subspace occupancy rather than score orientation.', '',
        'Equality qualification: free==bound gives approximately zero when k spans the centred target’s rank (tested through the actual bound arm), while k below rank retains exactly the omitted singular-energy fraction. '+
        'Centring removes the DC mismatch; it cannot make arbitrary higher-rank equality a zero of the specified truncated-energy loss. '+
        'Tests cover this rank tail, padding/target-gradient isolation, positive-dRSA priority/overflow, side handling and the weight-zero full-objective/aux/all-gradient identity against 22cb321. '+
        '**64 tests passed** (stage-2, centre/bootstrap arithmetic, existing Fv/label/release tests); log: '+link(out,'tests-809501.log')+'. '+
        'Optional loader-side crystal SVD precomputation was left out to keep this correction minimal.', '',
        'Calibration loads the supplied p6c selected checkpoint. It averages gradients before taking norms on **three fixed minibatches of eight PINDER and eight pKPDB training complexes**, evaluated as one-complex microbatches. '+
        'PINDER records are the eight locally available fraction-0.5 examples with byte-pinned real PeSTo oracles; pKPDB records are a seeded fraction-0.5 training sample of size 100–600 residues. '+
        'Production pKPDB graphs are constructed read-only in RAM from existing verified inputs; no store is built. All asym50 loss weights, dropout 0.1, mask oracle/keep/probability and bonded-Cys rules are retained. '+
        'This small, size-limited calibration is not an estimate over every training bucket. The shared encoder keys are `'+', '.join(gradient['encoder_keys'])+'`; task heads and terminal-only maps are excluded.', '',
        '| Fixed minibatch | ‖g PINDER‖ | ‖g pKPDB‖ | ‖g joint‖ | ‖g top-k, unweighted‖ | Unweighted ratio | Ratio at W=0.26 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in gradient['records']:L.append(f"| {r['visit']} | {r['pinder_encoder_gradient_norm']:.4f} | {r['pkpdb_encoder_gradient_norm']:.4f} | {r['current_encoder_gradient_norm']:.4f} | {r['unweighted_topk_encoder_gradient_norm']:.4f} | {r['ratio_unweighted']:.4f} | {r['ratio_unweighted']*.26:.2%} |")
    L+=['',f"The exact median-ratio calibration gives W={gradient['proposed_weight']:.6f}; **use W=0.26**, giving a median {gradient['median_unweighted_ratio']*.26:.2%} shared-encoder gradient contribution. "+
        'The previous W=0.03 would contribute only about 0.53–0.69% on these fixed joint minibatches. '+
        'This is a gradient-budget choice, not a tuned performance optimum. Source IDs, per-microbatch losses/masks and oracle/checkpoint hashes: '+link(out,'gradient-calibration-joint.json')+'. '+
        'The PINDER-only calibration is also retained in '+link(out,'gradient-calibration.json')+'.', '',
        'Exact fixed crystal-arm additions to the unchanged p6c-control recipe (quartet weights zero):', '',
        '```text','--edge-topk-weight 0.26 --edge-topk-target crystal --edge-topk-k 4 --edge-topk-cap 64','```','',
        'Complete command: '+link(out,'fixed-crystal-arm.sh')+' (not submitted). Cumulative diff from 22cb321: '+link(out,'edge-spectral-stage1b.diff')+'; the focused stage-2 correction: '+link(out,'stage2-fixes.diff')+'.', '',
        '**Cost estimate only — 67 whole Fvs plus 100 hetero validation complexes.**','',
        'Because step 2 passes, the forecast uses all 67 whole Fvs (H+L jointly plus Ag: 134 units) and 100 size-spread hetero complexes (200 units). '+
        'No surfaces for these records were computed. The forecast matches each future unit by residue count to 15 neighbours in 838 successful cached native units. '+
        'Existing full-mesh MATLAB geodesic cost is retained; patch extraction and descriptor inference scale to the selected centres, with both orientations. '+
        'The range sums empirical per-unit 10th/90th percentiles and adds 25% for retries/overhead; it is a planning range, not a statistical CI or a whole-Fv timing benchmark.', '',
        '| Cohort | Complexes / surfaces | Expected residue centres | CPU-hours, median incl. reserve [planning range] | Packed target budget | Optional retained meshes (raw estimate) |',
        '|---|---:|---:|---|---:|---:|']
    for name,r in cost['summary'].items():
        lo,med,hi=r['cpu_hours_with_25pct_reserve'];L.append(f"| {name} | {r['complexes']} / {r['units']} | {r['centres']:,} | {med:.2f} [{lo:.2f}, {hi:.2f}] | {r['target_bytes_estimate']/1e6:.1f} MB | {r['mesh_bytes_raw_estimate']/1e6:.1f} MB |")
    max_vertices=max(u['estimated_vertices'] for u in cost['units']);scratch=24*max_vertices**2/1e9
    L+=['',f"Persisting only paired residue-centred targets needs approximately 35 MB and a proposed **8-file packed layout**; optional retained meshes add about 111 MB and another ~8 files. "+
        f"Scratch is not measured: a conservative three-dense-array allowance at the largest forecast mesh is {scratch:.2f} GB per concurrent worker; source coordinates and worker scratch are outside the persistent budget. "+
        'Sparse MATLAB intermediates may use less. CPU-hours assume single-thread numerical stages; inference timing is scaled from cached receipts and is not a new centre-only CPU benchmark. '+
        'Preparation failure rates and multichain Fv behaviour remain extrapolations. Details and the 100 selected hetero IDs: '+link(out,'cost-estimate.json')+'.', '',
        '**Verification and stop.** '+link(out,'checks.json')+' verifies exact target lookups, centre distances, frozen author runtime, checkpoints, source pins, identical evaluation counts and tests. '+
        'The earlier report bytes are preserved. Changes remain uncommitted on `edge-spectral`; the original quartet session is untouched. '+
        'No new surfaces, stage-3 head or neural training was started.']
    section='\n\n'+'\n'.join(L)+'\n';(out/'REPORT-stage1b.md').write_text(section)
    before=(out/'REPORT-before.md').read_bytes();assert destination.read_bytes()==before,'Report changed since task began; refusing to overwrite'
    with destination.open('ab') as handle:handle.write(section.encode())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--destination',required=True);a=p.parse_args();main(a.root,a.out,a.destination)
