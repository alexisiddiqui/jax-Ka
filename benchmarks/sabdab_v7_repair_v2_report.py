"""Render the requested v2 section; appending is a separate single cat operation."""
from pathlib import Path
import collections,json
from pkabench.runtime import require_compute,atomic_json
from sabdab_v7_repair_v2_finalize import ROOT,V1,read


def link(name,label=None):return f'[{label or name}]({ROOT/name})'
def number(n):return f'{n:,}'
def pair(d):return f"{d.get('train',0):,} / {d.get('validation',0):,}"
def cell(r):return '—' if not r else f"{r['median']:.3f}/{r['p95']:.3f} ({r['n_sites']:,})"



def reason_label(value):
    if 'Filled-gap peptide geometry failed' in value:return 'Peptide geometry failed'
    if 'Flanking-residue RMSD >1.0 A' in value:return 'Flanking RMSD >1.0 Å'
    if 'No template found' in value:return 'No force-field template'
    if 'Particle coordinate is NaN' in value:return 'NaN coordinates'
    if value=='passed':return 'Passed'
    return value


def outcome_text(counts):
    combined=collections.Counter()
    for label,n in counts.items():combined[reason_label(label)]+=n
    return '; '.join(f'{label}: {n:,}' for label,n in sorted(combined.items()))


def run():
    require_compute(threads=2)
    summary=read(ROOT/'repair-summary.json');outcome=read(ROOT/'outcome-summary.json');validation=read(ROOT/'validation-summary.json')
    native=read(ROOT/'native-preservation.json');reuse=read(ROOT/'reuse-verification.json');bundle=read(ROOT/'bundle-size.json');loader=read(ROOT/'loader-check.json');protect=read(ROOT/'protected-verification.json')
    sem=read(ROOT/'semantic-verification.json');membership=read(ROOT/'membership-verification.json');classc=read(ROOT/'class-C-release.json')['records']
    census=read(ROOT/'gap-failure-census.json');duplicate=read(ROOT/'duplicate-policy.json')
    lines=['', '## SAbDab v7 repair v2: fallback tiers and gap rescue','',
        f"Built **inactive** `pool-v7-repair-v2` under `{ROOT}` on the existing uncommitted `sabdab-v7-repair` branch. All **7,480 prepared records** have a selected tier. Every originally kept native ID is present or has an explicitly reviewed duplicate representative swap: **{native['native_kept_present']:,}/{native['native_kept']:,} original IDs present**, **{len(native['representative_swaps']):,} swaps**, **0 unexplained losses**. Each role at every funnel stage is at least its native count. "+link('native-preservation.json')+'.', '',
        '**Method, fixed protocol and pins.** '+link('rescue-protocol.md')+' was written before attempts, and '+link('gap-failure-census.parquet')+' was completed before rescue jobs. The census has '+f"{outcome['geometry_failure_records']:,} failed records and {outcome['gap_census_rows']:,} short-gap entries ({outcome['gap_counts_by_kind']})."+' It retains chain, assigned role, internal/terminal kind, length, and pre-relax observed-flank C–N span. This span is from the observed C before a missing internal segment to the observed N after it; it is not claimed to be an already formed peptide bond. Terminal tails have no closing pair and carry null distance. The observed internal-span min/median/p95/max (Å) is '+ '/'.join(f'{x:.3f}' for x in outcome['observed_pre_relax_flank_CN_quantiles_A'])+'. '+link('gap-failure-census.json')+' retains the full kind/role/length table.','',
        'The frozen v1 pipeline and pins remain: base `9bd1225f0c17a28c73ea9def096a09c9dee48a46`, native prep/teacher chain `2e92122`, graph featuriser `5311242`, published split authority `config/v7-split-authority-v2.json`; PDBFixer 1.12.0, OpenMM 8.3.1 and the existing fixed-coordinate CPU pKAI/pKAI+ 1.2.0 AB/A/B exports. Short means internal 1–3 residues or terminal 1–10; longer gaps and published scope omissions remain unmodelled. No download, installation, model training, GPU job, commit or push was performed. All scientific jobs used Coulson Slurm CPU with exactly `--mem-per-cpu=2G`. MaSIF was skipped because the quartet recipe does not use it.','',
        'For gap rescue, only the backbone atoms N/CA/C/O/OXT on the two nearest observed residues on each side of an **internal** gap are released throughout relaxation. Their observed side-chain atoms and every other observed heavy atom retain the 1,000,000 kJ mol⁻¹ nm⁻² restraint. Amber14 vacuum, the 500-iteration bonded prepass, 1,000-iteration full-energy/trans-steering stage, removal of steering and final 100-iteration restrained stage are unchanged. The all-observed-heavy RMSD gate remains ≤0.2 Å; flanking-residue RMSD is reported separately and must be ≤1.0 Å. C–N 1.15–1.55 Å, both angles 95–145°, trans within 30° (cis only before Pro) and the v1 clash policy/diagnostics are unchanged. The ≤0.0001 Å identity-preserving coordinate-round-trip restoration is unchanged. No alternate rescue protocol was selected after seeing outcomes.','',
        '**Selected fallback tiers.** First eligible passing tier wins: (a) full v1 repair or fixed rescue; (b) heavy-atom completion with every gap left unfilled, preserving original short-gap/short-tail masks; (c) native frames, labels, masks and graph bytes. A native-qualified record whose repaired output fails qualification is explicitly ineligible for that tier and falls back. Tier selection therefore never converts a native-qualified record into a discarded repair failure. The indexed provenance column `repair_tier` is also exported for every prepared ID in '+link('tier-selection.parquet')+'.','',
        '| Tier | Prepared records | Admitted train | Admitted validation |','|---|---:|---:|---:|']
    admitted={(r['repair_tier'],r['operational_role']):r['n'] for r in outcome['admitted_tier_role']}
    for tier in ['full','sidechain_only','native']:lines.append(f"| {tier} | {summary['tiers'].get(tier,0):,} | {admitted.get((tier,'train'),0):,} | {admitted.get((tier,'validation'),0):,} |")
    lines += ['', 'The full tier includes unchanged prepared records that already succeeded in v1. Per-residue flags and canonical source positions are in '+link('provenance/residues.parquet')+'; original native author mappings remain in the byte-identical prepared frames.', '',f"Reused **{reuse['frames_reused_from_v1']:,} successful v1 coordinate/teacher frames** by compressed SHA256. Native fallback prepared and teacher frames are copied byte-for-byte, joined by ID on read, and their prepared frames are included in the v2 packed payload. Graphs: **{reuse['graphs_reused_exact']:,} copied exactly**, including {reuse['graphs_reused_by_tier']}; **{reuse['graphs_new']:,} newly built** where no matching admitted graph existed. Existing successful repairs/labels and available matching graphs were not recomputed. "+link('reuse-verification.json')+' and '+link('graph-reuse.parquet')+'.','',
        '**Rescue outcomes.** Internal/mixed-gap record outcomes: `'+outcome_text(outcome['full_rescue_internal_or_mixed_outcomes'])+'`. Terminal-only outcomes: `'+outcome_text(outcome['full_rescue_terminal_only_outcomes'])+'`. Terminal rescue has no released internal flanks and no fictitious closing bond. Its rejected records identify the failed actual tail junction/within-tail C–N length, angle or omega rule; failures before geometry QC retain their exact exception. '+link('attempt-outcomes.parquet')+' keeps those rule counts and exact reasons; '+link('tier-attempts.parquet')+' keeps the full per-attempt QC. A failed full attempt continues to side-chain-only completion and then native fallback.','',
        '| Attempt tier | Outcome | Records |','|---|---|---:|']
    attempt_counts=collections.Counter()
    for r in outcome['attempt_outcomes']:attempt_counts[r['tier'],reason_label(r['category'])]+=r['n']
    for (tier,label),n in sorted(attempt_counts.items()):lines.append(f'| {tier} | {label} | {n:,} |')
    lines += ['', '| Selected repair QC | Value |', '|---|---:|',
        f"| Physically repaired records with clash QC | {outcome['selected_physical_records']:,} |",
        f"| Added heavy atoms | {outcome['added_heavy_atoms']:,} |",
        f"| Modelled short-gap residues | {outcome['modelled_short_gap_residues']:,} |"]
    for stage,count in outcome['selected_clash_totals'].items():
        lines.append(f"| {stage}: pairs <2 Å / <1.2 Å | {count['heavy_lt2_A']:,} / {count['heavy_lt1p2_A']:,} |")
    lines += ['', 'Selected non-native frames (including unchanged v1 successes) all-observed-heavy RMSD min/median/p95/max (Å): '+ '/'.join(f'{x:.5f}' for x in outcome['observed_heavy_rmsd_quantiles_A'])+'. Flanking-residue RMSD (selected internal rescues with released backbone atoms): '+ ('/'.join(f'{x:.5f}' for x in outcome['flanking_residue_rmsd_quantiles_A']) or '— (none selected)')+'. Full selected-record QC is in '+link('repair-qc.parquet')+'.','',
        f"**Class C.** Released the membership hold on all {len(classc)} original class-C records. Each retains its original long-gap site exclusions, and no long-gap residue is modelled. "+link('class-C-release.json')+' lists each record and protected-site count. Duplicate review then treats them by the same published-context rules as other qualifying records.','',
        '**Default label policy.** `exclude_rebuilt_site_labels` defaults to **true** in the pool/source manifest. It clears the shared pKa/Siamese loss mask for queries with `functional_atoms_rebuilt` or `modelled_residue`. Their coordinates, stored teacher values, queries and graph edges remain intact. Set the loader option to false to restore the original role masks. Ordinary rebuilt-sidechain residues whose functional atoms were not rebuilt remain usable. Counts below are after duplicate review; membership qualification uses the existing geometric/teacher role masks, with the optional supervision exclusion applied by the loader.','',
        '| Role | exclude_rebuilt_site_labels | Usable labelled sites | Labelled interface sites |','|---|---|---:|---:|']
    for r in sorted(summary['labelled_site_counts'],key=lambda r:(r['operational_role'],r['exclude_rebuilt_site_labels'])):lines.append(f"| {r['operational_role']} | {str(r['exclude_rebuilt_site_labels']).lower()} | {r['usable_labelled_sites']:,} | {r['interface_labelled_sites']:,} |")
    lines += ['', '| Role | exclude_rebuilt_site_labels | Records with a labelled interface | At 50% |', '|---|---|---:|---:|']
    for r in sorted(summary['labelled_interface_record_counts'],key=lambda r:(r['operational_role'],r['exclude_rebuilt_site_labels'])):
        lines.append(f"| {r['operational_role']} | {str(r['exclude_rebuilt_site_labels']).lower()} | {r['with_labelled_interface']:,} | {r.get('fraction_0p5_with_labelled_interface',0):,} |")
    lines += ['',
        f"**Repair-validation error.** Reused the 105 successful v1 validation repairs and native teacher baselines; reran exactly the 98 QC-rejected cases with the fixed rescue. **{validation['rescue_successes']} rescued**, **{validation['combined_successes']}/203 combined successes**, **{validation['failed']} residual QC failures**. Residual failures do not receive trusted pool labels. Independently replayed every combined-success error against the cached native teacher: {validation['exact_native_error_replays']}, maximum replay difference {validation['maximum_replay_difference']:.6f} pKa. "+link('validation-summary.json')+' contains both pKAI/pKAI+ state/type tables and deletion-length outcomes; '+link('validation-failures.parquet')+' retains every residual failure.','',
        'Combined-success pKAI errors below are median/p95 **|ΔpKa| (n)**. Self means a rebuilt or deleted/modelled residue; neighbours are other sites within 15 Å of the edit. Free combines each residue’s own A/B state. Paired error is `(AB−own free)repaired − (AB−own free)native`. Qualified interface requires the native geometric interface and both original role masks. These diagnostic errors are computed before the new optional rebuilt-label exclusion, so the evidence motivating that default remains visible.','',
        '| Group | Category | AB | Free | Paired | Qualified interface AB | Qualified interface paired |','|---|---|---:|---:|---:|---:|---:|']
    def find(group,category,state,subset='all'):
        rr=[r for r in validation['table'] if r['model']=='pkai' and r['group']==group and r['category']==category and r['state']==state and r['subset']==subset]
        return rr[0] if rr else None
    for group in ['ASP','GLU','HIS','CYS','TYR','LYS','ARG','NTERM','CTERM']:
        for cat,label in [('rebuilt_residue','self'),('neighbour_15A','neighbour ≤15 Å')]:
            free=[r for r in validation['table'] if r['model']=='pkai' and r['group']==group and r['category']==cat and r['state'] in ['A','B'] and r['subset']=='all']
            # Quantiles for the combined own-free population are read from errors,
            # not averaged across the separate A/B quantiles.
            import pyarrow.parquet as pq
            if not hasattr(run,'errors'):run.errors=pq.read_table(ROOT/'validation-errors.parquet').to_pylist()
            import numpy as np
            vv=[r['abs_dpKa'] for r in run.errors if r['model']=='pkai' and r['group']==group and r['category']==cat and r['state'] in ['A','B'] and r['state']==r['side']]
            fr=dict(median=float(np.median(vv)),p95=float(np.quantile(vv,.95)),n_sites=len(vv)) if vv else None
            lines.append('| '+ ' | '.join([group,label,cell(find(group,cat,'AB')),cell(fr),cell(find(group,cat,'delta_AB_own_free')),cell(find(group,cat,'AB','qualified_interface')),cell(find(group,cat,'delta_AB_own_free','qualified_interface'))])+' |')
    lines += ['',
        '**Duplicate review and funnel.** The original guard is unchanged: parent PDB/component/role, whole-native-heavy geometry RMSD ≤0.002 Å and maximum error ≤0.005 Å, identical repaired chemistry, biological sides, true termini, query masks under both label settings and target-key inventory; complete-link lexicographic representatives. Teacher values do not choose membership. '+link('duplicate-pair-checks.parquet')+' and '+link('membership-verification.json')+' retain the pair proofs and independent representative replay. Original scope holds remain in force.','',
        '| Funnel stage | Native train / validation | v1 train / validation | v2 train / validation |','|---|---:|---:|---:|']
    for r in summary['funnel']:lines.append(f"| {r['stage']} | {pair(r['native'])} | {pair(r['v1'])} | {pair(r['v2'])} |")
    if native['representative_swaps']:
        lines += ['', '| Native-kept ID | Reviewed representative | Role |','|---|---|---|']
        for r in native['representative_swaps']:lines.append(f"| {r['unit_id']} | {r['representative_id']} | {r['operational_role']} |")
    lines += ['',
        f"At 50%: **{summary['sabdab_ab_ag_units_per_epoch_50pct']:,} SAbDab Ab/Ag units + 216 unchanged PINDER Ab/Ag units = {summary['sabdab_ab_ag_units_per_epoch_50pct']+216:,} Ab/Ag units per paired-source epoch**. PINDER/pKPDB membership, fractions, TSV bytes and source-manifest bytes are identical to native. Pool table/candidate: "+link('pool-v7-repair-v2/candidate.json')+'; `release_active: false`.','',
        f"**Loader and verification.** The actual `PairedSource` loader checked {len(loader['records'])} records across all three tiers and both published roles under both label settings: finite arrays, exact targets, padding, whole-Fv side membership and no opposite-side free-branch edges. The graph arrays were identical between label settings. "+link('loader-check.json')+'. Full admitted-record semantic checks passed for '+f"{sem['checked']:,} records"+'; '+link('semantic-verification.json')+'. '+link('protected-verification.json')+f" confirms {protect['v1_files_unchanged']} v1 artifact files and {protect['v1_source_files_unchanged']} v1 source files remained unchanged. Native inputs/pools and run40/run42 outputs were not edited by this task. The targeted tests passed 20/20; "+link('tests.xml')+'.','',
        f"**Packed transfer payload.** **{bundle['bytes']:,} bytes ({bundle['bytes']/1024**3:.3f} GiB), {bundle['files']} files**: v2 coordinate/teacher frames, exact native fallback prepared frames, packed graphs, residue/tier provenance, inactive pool tables and source patch/pins. "+link('bundle-size.json')+' lists the exact packed files. Shared baseline PINDER/pKPDB graph stores remain additional prerequisites. Validation/temporary worker artifacts are not part of this training transfer count. Completed per-complex worker files lived under compute-node `/tmp`; permanent outputs are sharded.','',
        'Uncommitted source: '+link('source.patch')+'; exact source/input pins: '+link('source-inputs.json')+'.','',
        '**Proposed commit message:** `Preserve native SAbDab records with tiered repair and fixed gap rescue`.','',
        'Stopped after appending this section.','']
    text='\n'.join(lines);(ROOT/'repair-v2-section.md').write_text(text)
    atomic_json(ROOT/'report-ready.json',dict(section=str(ROOT/'repair-v2-section.md'),title='SAbDab v7 repair v2: fallback tiers and gap rescue',release_active=False))

if __name__=='__main__':run()
