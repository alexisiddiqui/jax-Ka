# Strict external v7 hard-test feasibility audit

The local `v7-hardtest` branch starts at committed main
`9bd1225f0c17a28c73ea9def096a09c9dee48a46`. It does not change the operational
validation partition, native preparation, teacher, graph pipeline or existing
stores. This audit never evaluates a trained predictor on a test cohort.

`config/hardtest-profile-v1.json` declares thresholds before sequence
feasibility. The temporal boundary is inferred from the latest `SABDABupdate`
in the complete pinned ML v0.3.0 table (8 October 2026), rather than from PDB
deposition dates. The source README documents October, without an explicit
day-level author cutoff. The audit retains this distinction in its receipts.
Initial releases come from RCSB revision history. External PDBs are screened
without a deposition-date prefilter.

All stages require Coulson CPU Slurm with exactly `--mem-per-cpu=2G`. The
receipts and packed inputs live in `_runtime/sabdab-v7-hardtest-v1`. Download
permission covers the current SAbDab summary and candidate RCSB mmCIFs only.
Other inputs, ANARCI, MMseqs2 and reference models are already local.

The stage scripts are `sabdab_v7_hardtest_download.py`,
`sabdab_v7_hardtest.py inventory --workers 8`,
`sabdab_v7_hardtest_candidates.py`, `sabdab_v7_hardtest_references.py`,
`sabdab_v7_hardtest_legacy.py`, `sabdab_v7_hardtest_assess.py`,
`sabdab_v7_hardtest_seedfree.py`, and `sabdab_v7_hardtest_verify.py`, all under `benchmarks/`. Reference assembly
and candidate extraction may run independently; legacy donor supplementation
requires completed reference assembly; assessment requires completed candidate
numbering and reference supplementation. Every case remaining in any cell of the grid then receives explicit all-target
MMseqs align comparisons with no prefilter. If its exporter fails, installed
Biopython local alignment can independently establish positive rejection
witnesses with BLOSUM62, gap open 11 and extension 1. This supplemental
validation never certifies an absence or changes the identity/coverage gates.
Verification requires this validation and the refreshed assessment.
The actual submitted Slurm scripts and job receipts are retained with the run.

SAbDab references include every published train/test instance and antibody
type, including entries without retained antigens. Existing PINDER/pKPDB
references conservatively include the entire earlier development inventory;
coverage of the final v7 unit IDs is checked separately. AF references include
all acquired full model sequences plus every model in the historical local AF
archive. Positive rejection witnesses suffice to exclude a candidate even
when another donor or antibody comparison remains unassessed. Absence of a
hit does not certify missing reference provenance as clean.

Antigen identity is recomputed from exported aligned sequences with backtraces
enabled. It is exact match count divided by alignment length, with
coverage from unrounded alignment endpoints. At least half of either chain
must align. IMGT CDR comparisons preserve insertion keys and use the sum of
per-loop longer lengths, keeping reference heavy/light pairing within a
single unit. VHH comparisons use heavy loops against all reference heavy
chains. H3 uses its longer loop length. The 3×3 threshold grid is descriptive;
only profile-v1 could define a future frozen cohort.

If no candidate survives novelty and assessment, native preparation, teacher
qualification, graphs and clustering have empty inputs. There is no frozen
manifest or `frozen_not_evaluated` addendum in that case. Any nonempty remainder
requires the unchanged native v7 preparation, masks, pKAI interface-query
qualification and packed graphs before a freeze decision. The audit scripts
alone cannot certify such a nonempty remainder or publish a frozen cohort.
Run38 repair code is excluded; a future repaired variant must use identical
repaired development and hard-test preparation.

The broad legacy sequence inventory contains a nonprotein `AX` sequence from
`pkpdb:1loc` (muramyl D-dipeptide ligand). It is excluded from final antigen
rejection witnesses. Final supplemental witnesses use explicitly retained,
resolved protein/peptide antigen sequences from all published SAbDab instances,
with source unit, chain and partition recorded. Positive violations against
this authoritative subset suffice to reject; no absence is certified clean
against the wider reference universe. Short retained peptide matches remain
a consequence of the predeclared either-chain coverage denominator and are
reported as such rather than as full-antigen biological homology.
