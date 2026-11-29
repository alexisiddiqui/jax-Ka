# Unmasked profile-v2 continuation

The approved `BRIEF-v7-hardtest-v2b.md` fixes the antigen search implementation
without changing the profile-v2 or split-authority addendum. The fixed profile
SHA256 is `201ffe3206e50f593424674c6f8260e064d4c7d9fdc76f7b5de514d5b58a4af2`.
Run41 remains a recorded search-sanity failure, with its files preserved.

All new artifacts use the `v2b-` prefix in the existing
`_runtime/sabdab-v7-hardtest-v2` directory. The implementation is
`benchmarks/sabdab_v7_hardtest_v2b.py`, followed by the `_assess.py` and
`_verify.py` scripts. The retained Slurm scripts use CPU allocations and exactly
`--mem-per-cpu=2G`. No downloads, model evaluation, commits or pushes are part of
this continuation.

MMseqs2 runs `createdb` and `search --prefilter-mode 2` (the explicit nofilter
mode), with `--mask 0 --mask-lower-case 0 --comp-bias-corr 0`, alignment mode 3,
backtraces, no identity or coverage admission filter, and all acceptance limits
set above the reference sequence count. The installed `--exhaustive-search`
option alone does not select nofilter mode. Local scoring is BLOSUM62 with gap
open 11 and extension 1. E-value is 1,000,000. The primary screen and descriptive
30/40/50 antigen grid use exact identities recomputed from original aligned
letters, and the unchanged profile-v2 coverage and aligned-pair requirements.

The installed `convertalis` crashes on nofilter results containing empty `0M`
backtraces with invalid start coordinates. The native alignment DB is retained
in full. A strict CIGAR decoder exports every nonempty alignment, checks all
sequence lengths/endpoints and preserves empty native records separately.
Stored identities can differ for ambiguous source residues, so original letters
govern the identity calculation. Disagreements are retained explicitly. The
six preselected controls, with two exact reference copies apiece, must pass at
100% identity and 100% coverage before any feasibility count. Controls are the
three run41 queries, the shortest available antigen of any length, a second
low-complexity antigen chosen by lowest Shannon entropy among sequences of at
least eight residues and entropy at most three bits (excluding the original
controls), and the median-length antigen. Sequence key breaks ties. Selection
uses the combined candidate inputs and no search outcomes.

Nested candidates are the unchanged 573 native operational validation records.
The training reference contains every published train instance, regardless of
qualification; the exact v7 PINDER/pKPDB train-unit inventory; and AF donor
accessions explicitly routed to training recipients. External candidates reuse
run39's post-snapshot inventory and full unchanged reference database. Missing
or ambiguous candidate sequences/numbering never establish eligibility. A
positive violating witness establishes rejection even when other comparisons
remain unassessed. No unassessed donor comparison can establish a survivor.

Antibody comparisons use exact integer matches at shared IMGT positions and
the sum of per-loop longer lengths. Paired heavy and light loops stay within
one reference unit. VHH and H3 comparisons cover all available reference heavy
chains. Scalar witness checks independently reproduce the chosen scores.

The operational validation membership stays unchanged. A frozen nested subset
would remain part of operational validation, and would not be an independent
validation-exclusive holdout. The size gate remains at least 100 qualifying
nested complexes and 40 within-set clusters; external has no minimum. A repaired
variant must later use run38's identical pipeline for development and test.
The final counts, verification and freeze decision are recorded in the v2b
report section and its linked receipts.
