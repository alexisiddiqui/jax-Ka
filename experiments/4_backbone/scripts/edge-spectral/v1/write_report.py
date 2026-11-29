"""Render the requested report from completed, checked diagnostics."""
import argparse,csv,json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

def read(p):return json.loads(Path(p).read_text())
def fmt(x):return 'NA' if x is None else f'{x:.4f}'
def stat(x):return f"{fmt(x['value'])} ({x['n']})"

def main(out,destination):
    out=Path(out);d=read(out/'diagnostics.json');leak=read(out/'leakage.json');inputs=read(out/'leakage-inputs.json')
    checks=read(out/'checks.json');assert checks['passed']
    verdict=(out/'verdict.txt').read_text().strip();assert verdict and '\n\n' not in verdict
    cov=d['descriptor_coverage'];coverage=read(out/'coverage-inventory.json')['val'];flagged={r['id'] for r in leak['records'] if r['affected']}
    with (out/'affected-validation.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['id','stratum','whole_Fv','training_PDB','test_PDB','detected_reasons'])
        for r in leak['records']:
            if r['affected']:w.writerow([r['id'],r['stratum'],r['Fv'],r['pdb_train'],r['pdb_test'],','.join(r['reasons'])])
    with (out/'probe-r2-per-dimension.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['cohort','probe','orientation','dimension','patch_R2','residue_mean_R2'])
        for scope,arms in d['probe'].items():
            for name,result in arms.items():
                if result is None:continue
                for orientation,label in enumerate(['straight','flipped']):
                    for k in range(80):w.writerow([scope,name,label,k,result['R2_per_dim'][orientation][k],result['residue_mean_R2_per_dim'][orientation][k]])
    with (out/'spectral-energy.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['population','cohort','class','centering','matrix','target_subspace','k','mean_energy_capture','complexes'])
        for population,field in [('native','spectral_native'),('common_MaSIF','spectral_common_MaSIF')]:
            for scope,classes in d[field].items():
                for cls,row in classes.items():
                    for treatment in ['raw','centred','training']:
                        for key,value in row[treatment]['capture'].items():
                            source,target,k=key.split('|');w.writerow([population,scope,cls,treatment,source,target,k,value['mean'],value['n']])
    L=['# Edge spectral / MaSIF diagnostics and top-k loss', '',
       'Completed '+datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')+'. Branch `edge-spectral`, based on `22cb321`. No commits or pushes. '+
       'No neural-model training, GPU jobs, downloads, store builds or MaSIF-head implementation. Ridge probes are the only fits. '+
       'Coulson allocations use exactly `--mem-per-cpu=2G`.', '',
       f'Outputs: `{out}`. Full machine results: [diagnostics.json]({out}/diagnostics.json).', '',
       '**Stage 1: population, descriptors and preparation.**', '',
       'Both supplied seed-17 model exports were checksum-verified. Tokens are the unmasked bound/free outputs of the frozen p6c-control '+
       'encoder after `aux_redge` layer normalisation; p5-control is scored beside it. All 783 v6c validation records were embedded, '+
       'including the 67 whole-Fv units. H+L retain their internal edges in the free pass.', '',
       '| Validation stratum | Records | Existing straight-descriptor coverage | Paired straight/flipped coverage now |',
       '|---|---:|---:|---:|']
    for name,select in [('hetero',lambda r:r['stratum']=='hetero'),('homo',lambda r:r['stratum']=='homo'),
                        ('whole-Fv Ab/Ag',lambda r:r['Fv']),('other Ab/Ag',lambda r:r['stratum']=='Ab/Ag' and not r['Fv'])]:
        group=[r for r in coverage if select(r)];covered=sum(r['covered'] for r in group)
        L.append(f'| {name} | {len(group)} | {covered} | {covered} |')
    v=cov['by_split']['val'];t=cov['by_split']['train']
    L+=['',f"Validation coverage is {v['records']}/783 records, {v['patch_centre_residues']:,} represented residues out of "
        f"{v['canonical_residues']:,} canonical residues in those records ({cov['all_validation_residues']:,} in the entire val set), "
        f"and {v['patches']:,} patch centres. {cov['represented_validation_surface_residues']:,} of "
        f"{cov['all_validation_surface_residues']:,} validation surface residues have descriptors. Training probe coverage is "
        f"{t['records']} records, {t['patch_centre_residues']:,} represented residues and {t['patches']:,} centres.", '',
        'Patch-centre mapping is the cached `canonical_residue_ids[owner]`: each cleaned mesh vertex inherits the residue of its nearest '+
        'original MSMS vertex, then the canonical graph-residue ID. It is not nearest Cα. The scorer averages 80-D descriptors over '+
        'all centres owned by each residue, separately for straight/flipped, then uses **negative Euclidean distance** between the '+
        'straight A mean and flipped B mean. Missing centres are excluded rather than filled with predictions or zeroes.', '',
        'The published cache contains straight descriptors only. The paired descriptors here were regenerated in a new output '+
        'folder from its existing meshes, faces and cached chemical fields, using the original 12 Å / 200-vertex MATLAB patch '+
        'pipeline and the frozen all-features 80-D checkpoint. No MSMS/APBS chemistry or structural preparation was rerun. '+
        'Both orientations were regenerated together; cached straight outputs were never mixed with newly flipped outputs. '+
        'The author flip negates shape index, DDC, H-bond and electrostatic features, preserves hydrophobicity, and uses '+
        '`theta = 2π - theta`. MATLAB/MDS regeneration is not byte-identical; per-unit straight-reconstruction errors are in '+
        f'[diagnostics.json]({out}/diagnostics.json).', '',
        'The other **738 validation records need 1,476 native partner surfaces**: 134 whole-Fv partner units (H+L jointly, antigen separately), '+
        'and 1,342 hetero/homo partner units. Their prepared coordinates already exist. Completing coverage needs the existing '+
        'partner exporter, MSMS/mesh cleanup, APBS, original MATLAB patches and both descriptor orientations, all into a new cache; '+
        'no structure download is required. The cache-only timing here excludes those surface/electrostatic costs.', '',
        '**Leakage audit.**', '',
        'The exact training/test lists were recovered offline from Git objects in the frozen author container at commit '+
        '`05d15e6bdcee6dc8eff0047735c2db59edcf70fc`, the same commit recorded in the active checkpoint provenance. '+
        'They are byte-identical to the container working copies. Training: **4,943 complexes / 4,721 PDBs**; '+
        'test: **959 complexes / 941 PDBs**. The active checkpoint data SHA256 is '+
        '`4541e79570cdefe0e741359a0601e9b8391a136544c7c26070cde1ec59fa7133`.', '',
        'Sequence comparison uses MMseqs at ≥70% identity and ≥80% coverage of **both** sequences. '+
        'Antibodies use the v6c H-or-paired-or-exact rule: heavy CDR3 ≥0.90 or summed IMGT CDR identity ≥0.80, '+
        'or heavy concatenated-CDR MMseqs 70/80; paired H and L must hit the same reference antibody; exact full antibody-chain '+
        'matches also count. Light-only CDR similarity is retained. Numbering and thresholds reuse the existing helpers.', '',
        '| Detected component (overlapping counts) | Validation records |','|---|---:|']
    reasons=Counter(c for r in leak['records'] for c in r['reasons'])
    for name,count in sorted(reasons.items()):L.append(f'| {name} | {count} |')
    L += [f"| **Unique affected (either list)** | **{leak['affected']}** |",
          f"| Training-list affected (PDB or sequence) | {leak['training_affected']} |",
          f"| Author-test-list affected (PDB or sequence) | {leak['testing_affected']} |",
          f"| Test-list PDB overlap | {leak['test_pdb_overlap']} |",'',
          'Sequence and CDR screening was run independently against **both** author lists. All excluded-cohort tables remove the union. '+
          'Training-list overlap is checkpoint-exposure leakage; author-test overlap is reported separately and conservatively removed, '+
          'without claiming the checkpoint trained on it. Components prefixed `test_reference/` refer only to that second screen. '+
          f"The independent test-list audit, including every affected record and hit, is [test-reference/leakage.json]({out}/test-reference/leakage.json).",'',
          f"Every affected ID and reason is listed in [affected-validation.tsv]({out}/affected-validation.tsv); full hits are in "
          f"[leakage.json]({out}/leakage.json). {len(flagged & {r['id'] for r in coverage if r['covered']})} of the 45 MaSIF-covered records are affected.", '',
          'Reference sequences remain incomplete under the no-download rule. Deposited mmCIFs cover 3,076 training PDBs; '+
          '459 further missing chain sequences were recovered from the existing pool prefilter, accepting only unique copy-1 author-chain mappings. '+
          f"{len(leak['missing_reference_pdbs'])} training PDBs still have no local reference sequences; "
          f"{len(leak['missing_reference_chains'])} have at least one unresolved required chain. Therefore **“without detected overlap” "+
          'is not a certified leak-free cohort**. '+
          f"The separate author-test screen has {leak['test_reference']['missing_reference_pdbs']} PDBs with no local sequences and "+
          f"{leak['test_reference']['missing_reference_chain_pdbs']} with at least one unresolved required chain. "+
          'PDB-ID checking itself covers the complete published lists.', '',
          '**Model-free and edge-head scoring on identical pairs.**', '',
          'Contact labels are crystal min-heavy-atom distance ≤10 Å on cross-side residues with free RSA ≥0.1. '+
          'Within-anchor AUROC uses interface residues on both sides and only anchors with a contact and a non-contact interface candidate. '+
          'Swaps use contact pairs with soft(d)>0.5, five same-stratum/role-matched decoys, and the historical seeds/rules. '+
          'Different-protein controls use hetero records; wrong-antibody controls hold antigen fixed and swap the antibody. '+
          'For each table cohort, every scorer uses identical pairs, eligible centres and decoy draws. Decoy pools are redrawn inside '+
          'the excluded cohort. Parenthesised counts are anchors or comparisons; NA means no eligible test, not zero performance.', '',
          'The historical scorer scripts execute at import, and `score_masked2.py` explicitly refuses import. '+
          'Pure metric/draw helpers are loaded directly from their ASTs; the forward uses the existing production JAX pair head. '+
          'The NumPy reference promotes intermediates to float64; the checked JAX path differs by at most 2.1e-6 on '+
          '65,536 test pairs and avoids that dense-scoring cost.', '',
          '| Cohort / scorer | Records | Contact AUROC | AP | Within AUROC (n) | Swap (n) | Ab/Ag swap (n) | Different protein (n) | Wrong antibody (n) |',
          '|---|---:|---:|---:|---|---|---|---|---|']
    def metricrow(scope,name,r):
        return f"| {scope} / {name} | {r['records']} | {fmt(r['contact']['auroc'])} | {fmt(r['contact']['average_precision'])} | {stat(r['within_anchor_auroc'])} | {stat(r['swap'])} | {stat(r['AbAg_swap'])} | {stat(r['different_protein'])} | {stat(r['wrong_antibody'])} |"
    for scope,label in [('all','all'),('without_detected_overlap','detected overlap excluded')]:
        for name in ['p6c-control','p5-control']:L.append(metricrow(label+' val',name,d['metrics'][scope][name]))
        for name,r in d['metrics'][scope]['common_MaSIF'].items():L.append(metricrow(label+' common',name,r))
    L+=['','Whole-Fv view uses both antibody chains together. The following all-residue contact AUROC/AP uses '+
         '`d < 4 + 3 ln(2) Å`, as `score_fv.py`, with exhaustive full-paratope/epitope vary-antigen and vary-antibody '+
         'controls. It is a different contact criterion/population from the surface/10 Å table.', '',
         '| Cohort / model | Fvs | Pooled AUROC | Macro AUROC | AP | Vary antigen | Vary antibody |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for scope,label in [('all','all'),('without_detected_overlap','detected overlap excluded')]:
        for name,r in d['whole_Fv'][scope].items():L.append(f"| {label} / {name} | {r['records']} | {fmt(r['auroc'])} | {fmt(r['macro_auroc'])} | {fmt(r['average_precision'])} | {fmt(r['vary_antigen'])} | {fmt(r['vary_antibody'])} |")
    L+=['','MaSIF whole-Fv coverage is **0/67**; no MaSIF whole-Fv performance is inferred from half-Fv caches.', '',
         '**Frozen linear probes.**', '',
         'Ridge alpha is fixed at 0.001 with patch-weighted training standardisation and an unpenalised intercept; no validation tuning. '+
         'Separate 80-D straight/flipped outputs are fit to the same centre-residue features. Free/bound probes use frozen '+
         '`aux_redge`-normalised p6c tokens. The non-encoder baseline uses one-hot residue type plus free RSA. '+
         'Patch-level R²/cosine count every centre (tokens repeat for centres of the same residue); residue-mean R² is also shown. '+
         'The residue-identity oracle measures the patch-level ceiling imposed by that repeated-token mapping.', '',
         '| Cohort / probe | Patch R² straight / flipped | Residue-mean R² straight / flipped | Cosine straight / flipped | Predicted complementarity Spearman |',
         '|---|---|---|---|---:|']
    for scope,label in [('all','all'),('without_detected_overlap','detected overlap excluded')]:
        for name,r in d['probe'][scope].items():
            if r is None:continue
            pair=lambda k:' / '.join(fmt(x) for x in r[k])
            L.append(f"| {label} / {name} | {pair('mean_R2')} | {pair('residue_mean_R2')} | {pair('mean_cosine')} | {fmt(r.get('complementarity',{}).get('spearman'))} |")
    L += ['',f'All 80 per-dimension R² values for both orientations and cohorts are in [probe-r2-per-dimension.tsv]({out}/probe-r2-per-dimension.tsv). '+
          'Predicted-complementarity discrimination is in the common-pair table above; '+
          f'[ridge-weights.npz]({out}/ridge-weights.npz) contains the fitted coefficients and training normalisers.', '',
          '**Spectral diagnostic.**', '',
          'Up to 64 free-surface residues per interaction side, fixed seed 17 plus CRC32(id); H+L are one side. '+
          'Free/bound matrices are pair logits. Crystal T = soft(d) × min(dRSA), matching the within target. '+
          'MaSIF T is negative descriptor distance. Effective rank is exp(entropy(singular values / their sum)). '+
          'Raw and complex-centred diagnostics are both retained; the rank table below uses centred matrices. '+
          'Four-matrix MaSIF comparisons intersect those same capped rows/columns with represented centres.', '',
          '| Cohort / class | Complexes | Free effective rank | Bound effective rank | Crystal effective rank |',
          '|---|---:|---:|---:|---:|']
    for scope,label in [('all','all'),('without_detected_overlap','detected overlap excluded')]:
        for cls,r in d['spectral_native'][scope].items():
            ranks=r['centred']['effective_rank'];L.append(f"| {label} / {cls} | {r['records']} | {fmt(ranks.get('free',{}).get('mean'))} | {fmt(ranks.get('bound',{}).get('mean'))} | {fmt(ranks.get('crystal',{}).get('mean'))} |")
    L+=['','On the common MaSIF-covered grids (all are other Ab/Ag), the centred ranks are:', '',
        '| Cohort | Complexes | Free | Bound | Crystal | MaSIF |','|---|---:|---:|---:|---:|---:|']
    for scope,label in [('all','all'),('without_detected_overlap','detected overlap excluded')]:
        r=d['spectral_common_MaSIF'][scope]['all'];ranks=r['centred']['effective_rank']
        L.append(f"| {label} | {r['records']} | "+' | '.join(fmt(ranks.get(name,{}).get('mean')) for name in ['free','bound','crystal','MaSIF'])+' |')
    L+=['','Exact stage-2 convention: centre the free prediction but retain the raw target. '+
        'The next table gives free-prediction energy captured in each target subspace.', '',
        '| Cohort / class / target | k=1 | k=2 | k=4 | k=8 | Usable complexes (k=4) |',
        '|---|---:|---:|---:|---:|---:|']
    for population,field in [('native','spectral_native'),('common MaSIF','spectral_common_MaSIF')]:
        for scope,label in [('all','all'),('without_detected_overlap','detected overlap excluded')]:
            classes=d[field][scope]
            for cls in (['all','hetero','homo','Ab/Ag','Fv'] if population=='native' else ['all']):
                r=classes[cls]['training']['capture']
                for target in (['crystal','bound'] if population=='native' else ['MaSIF']):
                    values=[r.get(f'free|{target}|{k}',{}) for k in [1,2,4,8]]
                    L.append(f"| {population} {label} / {cls} / {target} | "+' | '.join(fmt(x.get('mean')) for x in values)+f" | {values[2].get('n',0)} |")
    L += ['',f'The complete matrix-in-every-other-matrix top-k energy tables, by class, with/without detected overlap and for both '+
          f'raw/centred treatments, are in [spectral-energy.tsv]({out}/spectral-energy.tsv). '+
          'Self-capture curves and reciprocal captures are included; the table above is the training-relevant subset.', '',
          '**Verdict on MaSIF as a target.**', '',verdict,'',
          '**Stage 2 implementation and verification.**', '',
          f'Diff: [edge-spectral.diff]({out}/edge-spectral.diff). Existing modules changed: '+
          '`production_residue` (independent side-grid sampler, target-only SVD loss, provenance); '+
          '`production_loading._Source._residue` (enabled-only grid attachment); '+
          '`production_train.AuxEngine/train/main` (loss, telemetry, protocol and CLI). No new model parameters.', '',
          'For each usable complex, `S = mask * (free_logits - mean_real_pairs(free_logits))`; '+
          '`T` is crystal soft(d)×min(dRSA) or stop-gradient bound logits. Only T is decomposed. '+
          'The loss is `1 - ||U_T.T @ S @ V_T||² / max(||S||², 1e-8 * real_pairs)`, mean over usable complexes. '+
          'Padding is excluded, constant/empty targets are skipped, and numerical null singular vectors are removed. '+
          'This is the requested captured-energy objective with a finite zero-energy extension. It constrains a subspace, '+
          'not score polarity or the alignment within that subspace; the existing BCE remains in the objective.', '',
          'The new term always uses the **unmasked free pass**, like quartet loss. Existing hotspot-masked BCE/within terms '+
          'keep their preparation and sampling. H/L contacts cannot enter the cross-side grid. The term can also run without '+
          'the within loss; native edge-head/auxiliary inputs are required and alt-geometry arms are refused.', '',
          '**Tests: 8 new tests passed; 38 existing Fv/label/release tests passed (46 total).** '+
          'The isolated CPU probe compares loss, auxiliary outputs and every gradient bit-for-bit with `22cb321` at weight zero, '+
          'including extra grid fields. Active crystal/bound arms have nonzero encoder gradients. Tests cover NumPy projection values, '+
          'aligned/orthogonal matrices, padding/invalid complexes, constant targets, zero target gradients, independent sampling, '+
          'a three-chain whole-Fv grid and actual loader attachment. No parameter updates were performed. '+
          f'Test logs and checks: [checks.json]({out}/checks.json).', '',
          'Use the existing p6c-control recipe unchanged, then add one of these arms (keep residue/chain quartets at zero):', '',
          '```text',
          '# Crystal target',
          '--edge-topk-weight 0.03 --edge-topk-target crystal --edge-topk-k 4 --edge-topk-cap 64',
          '# Bound target',
          '--edge-topk-weight 0.03 --edge-topk-target bound --edge-topk-k 4 --edge-topk-cap 64',
          '```','',
          'Starting weight 0.03 bounds the added per-complex objective at about 0.03, versus residue-edge weight 0.1 and '+
          'within-listwise weight 0.3. For scale, uniform predictions give about 0.1386 for the weighted edge BCE/distillation '+
          'term (0.1 × 2 log 2), and 1.0397 for a full 32-candidate weighted within term (0.3 × log 32). '+
          'This is a modest regulariser budget, not a tuned optimum. The measured capture table '+
          'gives the frozen control’s unweighted loss as 1 minus its k=4 capture; multiply by 0.03 for its hypothetical contribution. '+
          'Using the same weight matches maximum budgets, not gradient norms.', '',
          'A complete native-v6c command pair is in '+f'[training-arms.sh]({out}/training-arms.sh). It uses your existing Isambard environment '+
          'and PeSTo hotspot store. These commands have **not** been submitted. '+
          'Stop point reached: no MaSIF projection head, neural training, commits or pushes.']
    destination=Path(destination);destination.write_text('\n'.join(L)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--destination',required=True);a=p.parse_args();main(a.out,a.destination)
