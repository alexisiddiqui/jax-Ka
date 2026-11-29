"""Append the requested repair receipt to the existing report, preserving its prefix."""
from __future__ import annotations
import collections,hashlib,json
from pathlib import Path
from pkabench.runtime import atomic_json,require_compute,digest
from pkatrain.augmentation_store import AugmentationStore
from sabdab_v7_repair_build import ROOT,H,read
import numpy as np


def link(name):
    return f'[{name}]({ROOT/name})'


def run(append=False):
    require_compute(threads=2)
    report=H/'fv-units-inbox/edge-spectral/REPORT.md';prefix=report.read_bytes();title='## SAbDab v7 repair: side chains + short gaps'
    if title.encode() in prefix:raise ValueError('Requested section already exists; refusing duplicate append')
    summary=read(ROOT/'repair-summary.json');validation=read(ROOT/'validation-summary.json');pool=read(ROOT/'pool-v7-repair-v1/summary.json');loader=read(ROOT/'loader-check.json');bundle=read(ROOT/'bundle-size.json');census=read(ROOT/'census.json')
    verification=read(ROOT/'semantic-verification.json')
    if verification['status']!='passed':raise ValueError('Full admitted-record semantic verification has not passed')
    class_c_holds=read(ROOT/'class-C-holds.json')['records']
    if not summary['class_C_stays_excluded']:raise ValueError('Requested original class C exclusion was not preserved')
    if read(ROOT/'membership-verification.json')['status']!='passed':raise ValueError('Post-hold complete-link selection differs')
    payload_bytes=bundle.get('payload_bytes',bundle['bytes']);payload_files=bundle.get('payload_files',bundle['files'])
    source_files={name:dict(bytes=(ROOT/name).stat().st_size,sha256=digest(ROOT/name)) for name in ['source.patch','source-inputs.json']}
    bundle.update(payload_bytes=payload_bytes,payload_files=payload_files,reproducibility_files=source_files,
        bytes=payload_bytes+sum(v['bytes'] for v in source_files.values()),files=payload_files+len(source_files))
    atomic_json(ROOT/'bundle-size.json',bundle)
    store=AugmentationStore(ROOT/'build-packed');results=[r['summary'] for r in store.rows];success=[r for r in results if r['status']!='failed'];withqc=[r for r in results if r.get('qc',{}).get('clashes_native')];peptides=[p for r in withqc for p in r['qc'].get('filled_gap_peptides',[])]
    versions=collections.Counter(r['qc'].get('openmm_version') for r in withqc)
    flags=collections.Counter();atoms=0;filled=0
    for r in store.rows:
        if r['summary']['status']=='failed':continue
        md=store.raw(r['id'])['metadata'];flags.update(p['provenance'] for p in md['residue_provenance']);atoms+=md['result']['qc'].get('new_heavy_atoms',0);filled+=sum(d['length'] for d in md['result']['qc'].get('filled_gaps',[]))
    lines=[title,'',f'Built an **inactive** repaired native variant under `{ROOT}` from all **7,480** packed prepared complexes. The defect census identifies **5,146** needing missing-heavy-atom/short-gap repair (4,436 train, 710 validation); all prepared records are accounted for. No production pool or quartet worktree was edited, and no commit, push, activation, GPU run or model training was performed.','',
    '**Method and pins.** New local branch `sabdab-v7-repair`, based on jax-Ka main `9bd1225f0c17a28c73ea9def096a09c9dee48a46`; work remains uncommitted. The native prep/pKAI chain is `2e92122`, and the graph featuriser is unchanged from `5311242`. `sabdab_labels.py` matches the frozen `rescope-code-v2` snapshot; that snapshot is not a Git repository and was left unchanged. The published `config/v7-split-authority-v2.json` remains the split authority. Input/code hashes and per-record native/repaired coordinate and teacher-frame hashes are retained in the packed manifests.','',
    'The existing **long-gap-v1** boundary is reused: short internal gaps **1–3 residues**, short terminal tails **1–10 residues**; internal >3 and terminal >10 remain unmodelled. Published antibody scope omissions remain omitted. PDBFixer `findMissingResidues` uses the deposited sequence restricted to the verified retained scope; only exact sequence-authoritative short entries survive. Unknown identities/alignment disagreements fail explicitly. `findMissingAtoms`/`addMissingAtoms` complete canonical heavy atoms without substitutions. If the initial PDBFixer round-trip changes only coordinates by at most 0.0001 Å while preserving every observed identity, a conditional retry restores those input coordinates exactly before the same Amber pipeline; all other failures and physical QC gates are unchanged. The starting coordinates are exactly the v7 chain-selected, altloc-selected, MSE-handled packed native input. Canonical repaired residue numbers are source sequence positions, with original author mappings retained for observed residues.','',
    f'OpenMM runtime versions observed in QC-bearing repair attempts: `{dict(versions)}`; PDBFixer **1.12.0**, both loaded from the existing `ibuilder-andd-v1` installation. No package, parameter, structure or model download/install was needed. Preparation/packing use the existing anm-pilot Python 3.11 environment; the real loader uses the existing ogqt Python 3.12 environment. Main preparation dependencies: NumPy {census["versions"]["numpy"]}, Biotite {census["versions"]["biotite"]}, PyArrow {census["versions"]["pyarrow"]}. pKAI **1.2.0** and its pKAI+ model use the exact native model/package pins, fixed-coordinate CPU protocol, AB/A/B states and true-terminus export.','',
    'Relaxation uses **Amber14 in vacuum**, CPU/one thread. A 500-iteration bonded geometry prepass precedes 1,000 full-energy iterations with fixed native heavy atoms and a 1,000 kJ/mol trans-peptide steering term on filled bonds; the steering term is removed before the final 100-iteration restrained Amber stage. Observed heavy atoms are initially fixed while new atoms/H relax, followed by harmonic observed-heavy restraints at **1,000,000 kJ mol⁻¹ nm⁻²**. Hydrogen protonation is only for force-field energy at pH 7; teacher/graph inputs retain canonical native residue identities and heavy atoms only. Artificial cap oxygens are discarded, while true-terminal completion follows the existing termini rule. Long/unresolved breaks remain separate segments; filled short gaps retain peptide bonds. Observed-heavy RMSD >0.2 Å fails. Filled-gap C–N lengths must be 1.15–1.55 Å, adjacent bond angles 95–145°, and peptide omega within 30° of trans (cis allowed only before Pro).','',
    '**Repair QC.** The per-residue provenance column and added-atom inventory are exported as '+link('provenance/residues.parquet')+'. Per-complex RMSD, native/completed/relaxed clash counts and all filled-gap peptide geometries are retained in '+link('repair-qc.parquet')+'; failure reasons and available failure QC are in '+link('repair-failures.parquet')+'. Clash counts are distinct-residue heavy pairs <2 Å, excluding peptide C–N and disulfide S–S; <1.2 Å is recorded separately. Clash totals and filled-bond ranges below include every attempt with the corresponding QC, including rejected geometries. RMSD quantiles and new-atom counts refer to successful records.','',
    '| QC item | Result |','|---|---:|',f'| Prepared records attempted | {len(results):,} |',f'| Failed records (explicitly listed) | {summary["failed"]:,} |',f'| Successful repair-needed records | {summary["repair_success"]:,} |',f'| Newly modelled short-gap residues | {filled:,} |',f'| Added heavy atoms in successful records | {atoms:,} |',f'| Residue provenance | `{dict(flags)}` |',f'| Observed-heavy RMSD min / median / p95 / max (Å; successful records) | '+ ' / '.join(f'{x:.5f}' for x in summary['rmsd_quantiles_A'])+' |']
    for status in ['qualified','no_qualified_interface','over_model_capacity']:
        lines.append(f'| Completed record status: {status} (before membership holds) | {summary["counts"].get(status,0):,} |')
    for field in ['clashes_native','clashes_completed','clashes_relaxed']:
        values=[r['qc'][field]['heavy_lt2_A'] for r in withqc];severe=[r['qc'][field]['heavy_lt1p2_A'] for r in withqc]
        lines.append(f'| {field}: total <2 Å / <1.2 Å | {sum(values):,} / {sum(severe):,} |')
    if peptides:
        cn=[p['CN_A'] for p in peptides];lines.append(f'| Filled-gap peptide bonds with QC (includes failed geometries in failure rows) | {len(peptides):,}; C–N min/max {min(cn):.3f}/{max(cn):.3f} Å |')
    def failure_kind(r):
        error=r.get('error','unspecified')
        for key in ['Filled-gap peptide geometry failed','Observed-heavy RMSD >0.2 A','Unknown/missing sequence identity',
                    'PDBFixer sequence alignment differs','No template found','Nonfinite Amber14 energy',
                    'Residual missing standard heavy atoms','PDBFixer changed observed identity/coordinate',
                    'Repair removed or renamed native heavy atoms','Repair added residues outside short-gap policy',
                    'pKAI process','pKAI prediction errors','TimeoutExpired','Particle coordinate is NaN']:
            if key in error:return key
        return r.get('stage','unknown')+': '+error[:160].replace('\n',' ')
    failures=collections.Counter(failure_kind(r) for r in results if r['status']=='failed')
    lines+=['', 'Failure categories (the linked failure table retains every affected ID and exact reason):', '', '| Reason | Records |', '|---|---:|']
    for reason,n in failures.most_common(20):lines.append('| '+reason.replace('|','\\|')+' | '+f'{n:,}'+' |')
    if len(failures)>20:lines.append(f'| Other exact failure categories | {sum(n for _,n in failures.most_common()[20:]):,} |')
    lines+=['','**Repair-validation label error.** The frozen cohort is 200 complexes with no recorded v7 sequence/missing-atom defects (100 per role), plus three separate rare internal-gap sensitivity complexes (lengths 1/2/3). The primary terminal deletion counts match the empirical short-defect distribution by largest remainder; the 19 naturally recorded internal gaps are too rare to enter that 200-case allocation, hence the explicit three-case sensitivity. On each complex, delete one balanced-target-type titratable side chain on each biological side when available and one short segment, then run the identical repair and native/repaired pKAI pipelines. The deleted atoms’ native ground-truth coordinates are withheld from repair; retained observed coordinates remain the restrained input. Validation plans, deletion keys, role/type counts and errors remain inspectable in '+link('validation-plan.json')+', '+link('validation-errors.parquet')+' and '+link('validation-failures.parquet')+'.',f'Completed **{validation["completed"]}/{validation["attempted"]}** validation repairs; **{validation["failed"]}** failures are retained. Values below are median / p95 **|ΔpKa|** across matched outputs, in pKa units. “Self” includes rebuilt side-chain and modelled-residue sites; neighbours exclude those sites and lie within 15 Å of a deleted/edited residue. The qualified-interface subset requires the native geometric interface and usable native/repaired masks for the assigned role; the JSON also retains the unfiltered geometric-interface subset. Free combines each residue’s own-partner A/B output; paired error is `(AB−own free)repaired − (AB−own free)native`.','', '| Group | Category | AB median/p95 (n) | Free median/p95 (n) | Paired median/p95 (n) | Qualified interface AB median/p95 (n) | Qualified interface paired median/p95 (n) |','|---|---|---:|---:|---:|---:|---:|']
    table=validation['table']
    # Recompute pooled free quantiles from the retained errors, avoiding average-of-quantiles.
    import pyarrow.parquet as pq
    errors=pq.read_table(ROOT/'validation-errors.parquet').to_pylist()
    if not all('qualified_interface' in r for r in errors):raise ValueError('Qualified-interface validation join missing')
    def cell(group,category,states,interface=False,qualified=True):
        v=[r['abs_dpKa'] for r in errors if r['model']=='pkai' and r['group']==group and r['category']==category and r['state'] in states and (not interface or (r['qualified_interface'] if qualified else r['interface']))]
        return '—' if not v else f'{np.median(v):.3f}/{np.quantile(v,.95):.3f} ({len(v):,})'
    for group in ['ASP','GLU','HIS','CYS','TYR','LYS','ARG','NTERM','CTERM']:
        for category,label in [('rebuilt_residue','self'),('neighbour_15A','neighbour ≤15 Å')]:
            lines.append('| '+group+' | '+label+' | '+ ' | '.join([cell(group,category,{'AB'}),cell(group,category,{'A','B'}),cell(group,category,{'delta_AB_own_free'}),cell(group,category,{'AB'},True),cell(group,category,{'delta_AB_own_free'},True)])+' |')
    replay=read(ROOT/'validation-independent-verification.json')
    lines+=['',f'Native teacher/error replay: {replay["counts"]}; maximum numerical replay difference {replay["max_replay_difference_pKa"]:.6f} pKa.','The error quantiles are conditional on successful repair; rejected geometries are counted as failures rather than assigned trusted labels. Native validation teacher inputs/outputs are retained in '+link('validation-native-baselines/manifest.json')+' and replayed independently in '+link('validation-independent-verification.json')+'. The complete per-state/per-type **pKAI and pKAI+** tables, including success/failure by deletion length, are in '+link('validation-summary.json')+'. The native build records no intrinsic pKAI noise estimate, so no model-noise comparison is invented. Its separate long-gap calibration used an upper bootstrap p95-error criterion of 0.1 pKa; that is a policy calibration threshold, not intrinsic model uncertainty. The measured repair error remains part of this inactive candidate’s evidence and does not establish release readiness.','',
    '**Masks, provenance and funnel.** Labels come only from their own repaired coordinate context. Partner distances, RSA, sites and query qualification are recomputed. Repaired missing-atom and short-gap defects are removed only after successful repair; original long-gap exclusions are explicitly retained. Component classes/radii (including untyped nonprotein 30 Å), true/artificial termini, disulfide Cys and ARG exclusion use the existing policy. The original 22 published-antigen scope holds remain withheld and are listed in `scope-holds-preserved.parquet`. Sites with rebuilt functional atoms or modelled residues remain usable when otherwise qualified and carry explicit flags. The required `rebuilt_sidechain` residue flag covers any newly completed heavy atom on an existing residue, including O/OXT; the separate functional-atom flag identifies affected titratable chemistry precisely.','', '| Usable-site flag (after duplicate review) | Count |','|---|---:|']
    for flag,n in sorted(summary['site_flags'].items()):lines.append(f'| {flag} | {n:,} |')
    lines+=['','Native residue provenance does not imply an unchanged label: neighbouring repairs alter its structural context. The neighbour validation errors quantify this effect.']
    lines+=['','| Funnel stage | Current train / validation | Repaired train / validation |','|---|---:|---:|']
    for r in summary['funnel']:lines.append(f'| {r["stage"]} | {r["current"].get("train",0):,} / {r["current"].get("validation",0):,} | {r["repaired"].get("train",0):,} / {r["repaired"].get("validation",0):,} |')
    lines += ['',f'Original excluded classes: `{summary["original_recovery_classes"]}`. Recovered after duplicate review: `{summary["recovered_after_review"]}`. **Class C stays excluded: {summary["class_C_stays_excluded"]}.** Duplicate review uses the same parent-PDB/component/role guard, entire-native-heavy geometry tolerances (RMSD ≤0.002 Å, maximum atom error ≤0.005 Å), repaired chemistry, biological sides, true termini, masks and target-key inventory, with complete-link lexicographic representatives. Label values do not choose membership; no exact teacher-cache alias is claimed. See '+link('duplicate-policy.json')+' and '+link('duplicate-pair-checks.parquet')+'.',
    f'The first membership audit found {len(class_c_holds)} original class-C records newly qualifying after short-defect completion, although every original long-gap site exclusion remained intact. To satisfy the brief’s explicit class-C exclusion, these records are held out at membership; no long-gap residue was modelled and no mask threshold was changed. '+link('class-C-holds.json')+' lists their IDs, retained long-gap exclusions and newly qualifying sites. The funnel includes this explicit hold; it must not be read as evidence that unchanged site masks alone guarantee the original excluded cohort stays excluded.',
    'All original kept native complexes have per-complex before/after usable interface-site counts (null repaired count for a failed repair, zero contribution to the new pool) in '+link('kept-interface-sites.parquet')+f'; the retained intersection has n={summary["kept_interface_site_delta"]["n"]:,}, total Δ={summary["kept_interface_site_delta"]["total"]:,}, mean Δ={summary["kept_interface_site_delta"]["mean"]:.2f}, median Δ={summary["kept_interface_site_delta"]["median"]:.1f}.',
    f'Of the original {summary["original_kept_records"]:,} kept records, {summary["original_kept_lost"]:,} are absent from the repaired pool. Counting those losses as zero pool contribution, their total usable interface sites change from {summary["original_kept_pool_interface_sites_before"]:,} to {summary["original_kept_pool_interface_sites_after"]:,}. The candidate therefore includes recoveries and losses; the retained-intersection gain alone does not describe the overall result.',
    '',f'**Inactive pools and loader.** '+link('pool-v7-repair-v1/candidate.json')+' uses the existing source-candidate index schema and points to the repaired SAbDab manifest. PINDER/pKPDB membership/TSV entries and source-manifest bytes are identical to `pool-v7-native-v1` / native candidate v2. Existing group fractions are frozen with them; new published SAbDab groups use the original seed/salt and interpolate between original stratum rank anchors. Published split assignments do not change. All tables keep `release_active: false`. The existing augmentation role guard remains enabled with no newly qualified SAbDab donors. Packed graphs use the unchanged `5311242` featuriser and endpoint convention. MaSIF surfaces were **skipped**, as the quartet recipe does not use them.',
    f'The real `PairedSource` loader checked {len(loader["records"])} candidate train/validation records ({sum(r["repair_needed"] for r in loader["records"])} requiring physical repair) across populated size buckets: finite features, exact attached teacher labels/masks, valid padding and whole-antibody H+L side membership where present; Ab–Ag edges cannot enter the free branch. '+link('loader-check.json')+f'. At 50%: **{pool["fraction_0p5"].get("sabdab",0):,} SAbDab Ab/Ag units + 216 unchanged PINDER Ab/Ag units = {summary["ab_ag_units_per_epoch_50pct"]:,} Ab/Ag units per paired-source epoch**. This is a data/loader receipt; the prior quartet mixed-optimizer integration is not claimed to have been completed here.',
    '',f'**Packed transfer delta.** The repaired coordinate/label/provenance shards, graph store, pool tables, source manifests and uncommitted source patch/pins require **{bundle["bytes"]:,} bytes ({bundle["bytes"]/1024**3:.3f} GiB), {bundle["files"]} files**. '+link('bundle-size.json')+'. Shared baseline PINDER/pKPDB graph stores remain additional existing prerequisites; relocation and target-filesystem verification belong to the later bundle/transfer step. Per-complex temporary files lived only under compute-node `/tmp`; completed workers cleaned their temporaries. Verified shard checkpoints were used when moving interrupted shards to freed AMD allocations. Permanent per-complex directories were not created.',
    '', '**Validation and source state.** All scientific jobs used Coulson Slurm CPU allocations with exactly `--mem-per-cpu=2G`; the report retains job logs, full record failures and test XML. The policy, peptide-bond, precision fallback, labels, ownership and pKAI checks passed 19 tests. Source remains uncommitted on the new branch; the frozen native preparation, native teacher/graph stores, production pools and `jax-Ka-v7-quartet` were left unchanged.',
    'Independent verification of every admitted repaired record passed: '+link('semantic-verification.json')+'. This checks observed chemistry/RMSD, short-gap identity scope, retained long-gap/component exclusions, residue/query provenance, re-exported AB/A/B teacher coordinates, label keys, exact graph targets/masks/weights, finite arrays, and biological-side ownership of free-branch edges.',
    'Recomputing complete-link representatives after all original-scope and class-C eligibility holds reproduces the final membership exactly: '+link('membership-verification.json')+'.',
    '', '**Proposed commit message:** `Add audited SAbDab v7 side chain and short gap repair`.', '', 'Stopped after appending this section.','']
    lines[-4:-4]=['Uncommitted code: '+link('source.patch')+'; exact source/brief pins: '+link('source-inputs.json')+'.','']
    rejected=read(ROOT/'validation-rejected-summary.json')
    diagnostic_errors=pq.read_table(ROOT/'validation-rejected-errors.parquet').to_pylist() if (ROOT/'validation-rejected-errors.parquet').exists() else []
    extra=['','**QC-rejected validation sensitivity.** The identical frozen repair was replayed for rejected cases and its final coordinates labelled for diagnostics only; these outputs never enter the pool. '+str(rejected['statuses'])+'. This avoids treating the successful subset as the entire intended repair cohort. '+link('validation-rejected-summary.json')+' retains full pKAI/pKAI+ state/type tables; '+link('validation-rejected-diagnostics/manifest.json')+' retains the rejected structures and paired teacher inputs/outputs.','',
        '| Group | Rejected self AB median/p95 (n) | Rejected neighbour AB median/p95 (n) | Interface self AB median/p95 (n) | Interface neighbour AB median/p95 (n) |','|---|---:|---:|---:|---:|']
    saved_errors=errors;errors=diagnostic_errors
    for group in ['ASP','GLU','HIS','CYS','TYR','LYS','ARG','NTERM','CTERM']:
        extra.append('| '+group+' | '+' | '.join([cell(group,'rebuilt_residue',{'AB'}),cell(group,'neighbour_15A',{'AB'}),cell(group,'rebuilt_residue',{'AB'},True,False),cell(group,'neighbour_15A',{'AB'},True,False)])+' |')
    errors=saved_errors
    index=next(i for i,line in enumerate(lines) if line.startswith('**Masks, provenance and funnel.**'))
    lines[index:index]=extra+['']
    appendix='\n\n'+'\n'.join(lines)
    (ROOT/'report-section.md').write_text(appendix)
    if not append:
        store.close();return
    with report.open('ab') as handle:handle.write(appendix.encode())
    if report.read_bytes()[:len(prefix)]!=prefix:raise RuntimeError('Existing report prefix changed')
    atomic_json(ROOT/'report-append-receipt.json',dict(prefix_bytes=len(prefix),prefix_sha256=hashlib.sha256(prefix).hexdigest(),report_sha256=digest(report),section=title,release_active=False))
    store.close()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--append',action='store_true')
    run(append=parser.parse_args().append)
