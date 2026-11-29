# 10 — Whole-Fv Ab/Ag units

Status: **steps 1–2 complete; stopped before training changes** (2026-11-21).
Branch/worktree: `abag-fv-units`, `~/jax-Ka-fv`, based on main `d2c7f82`.

## Scope and the earlier MaSIF units

The existing PINDER MaSIF partner units preserve the supplied two-chain PINDER
record. A Fab represented by H–Ag or L–Ag therefore remains a half-Fv. The
earlier MaSIF release is not relabelled as whole-Fv and is unchanged here.

This step reconstructs the observed H + L + antigen assembly. It follows the
existing Fv-check scripts' full-observed-chain convention, retaining constant
domains where present. ANARCI variable-domain boundaries are recorded and used
for the **VH–VL** geometry check. No atoms, loops or side chains are invented;
there is no protonation, minimisation, teacher inference or model training.

## Step 1 results

| Outcome | Training | Validation | Total |
|---|---:|---:|---:|
| Assembled original Fab records | 299 | 82 | 381 |
| Distinct whole-Fv structures after merging | 260 | 81 | 341 |
| Merged duplicate H–Ag/L–Ag records | 39 | 1 | 40 |
| Dropped Fab/unsupported architecture records | 8 | 2 | 10 |

There are no train/validation duplicate structural units in this build. A full
CDR leakage screen of **both** recovered chains is still required in step 4;
this result does not establish absence of cross-PDB sequence leakage.

The unchanged-reference inventory retains 28,761 records, including all
28,470 non-Ab/Ag records, 283 identified single/tandem nanobody records and
eight scFv records. These architecture counts use the shared ANARCI role path;
the supplied legacy UniProt/species count scripts are retained as historical
audits, not used as production role assignments.

PINDER supplied 101 successful input reconstructions, becoming 61 distinct
structures after duplicate merging. RCSB supplied 280 further structures.
Exactly **242 PDB mmCIF files / 242 HTTP requests** were used, restricted to the
frozen Fab-candidate allowlist and below the approved cap of 300. All downloads
entered a new empty `rcsb/` folder. Full deposited polymer sequences were also
numbered, so unresolved coordinates do not erase the H/L role or CDR evidence.

## Drops

Eight records failed the 2 Å superposition gate: one `6c9u`, four `3jcx`, two
`2qql` and one `3j1s` record. Their best joint own-chain/antigen fits were
16–30 Å; they were not repaired by relaxing the gate. Two records contain
tandem-heavy architectures that cannot be assigned a conventional single
complementary H/L pair: training `8blq__A1_UNDEFINED--8blq__D1_P35225` and
validation `4hjj__B1_UNDEFINED--4hjj__A1_Q14116`. They are held for explicit
architecture review. The known tandem VHH `6ul6` remains unchanged.

Every dropped record, reason, fit attempts and available domain evidence is in
`drops.json`. Neither unsupported tandem-heavy case is silently called a
nanobody or given an invented light chain.

## Code and data

The existing `benchmarks/masif_partner_units.py` is the entry point. Shared
ANARCI role helpers are reused by `masif_pkpdb_abag.py`; its original numbering
output stays unchanged unless `details=True` is requested. Assembly orchestration
is in `masif_fv_units.py`; the sequence/Kabsch and mmCIF helpers adapted from
`scripts/pool-v5/fv-check/` are in `masif_fv_geometry.py`.

Output:

```text
~/_runtime/jax-Ka/pkabench/pretraining/pinder-pkai-fv-v1/
  entries/<id>/AB.cif.gz
  entries/<id>/structure.json
  manifest.json
  verification.json
  drops.json
  passthrough.json
  rcsb/<pdb>.cif.gz
  build/...
```

Only two files are stored per assembled entry. Compact metadata contains the
two logical side maps: output H and L belong to antibody side 0; output G is
antigen side 1. `map_A`, `map_B` and `map_AB` are embedded together and readable
through `read_partner_maps()`. Original residue identities, alias mappings,
input hashes, transformations and ANARCI references remain explicit.
`inventory_fv()` exposes H+L together with `labels_pending=True`.

For a fresh directory, `_HPC/submission/abag-fv-step1.sbatch` runs only audit,
PINDER recovery, bounded RCSB fetching, numbering, RCSB assembly, merging and
verification. All Slurm jobs use `--mem-per-cpu=2G`; no GPU was used. The
historical count scripts are under `scripts/fv-units/` with explicit input
headers and configurable pool paths.

## Validation

Independent readback passed all 341 entries. It replays the source transforms,
checks the RMSD and variable-domain CA gates, verifies atom names/elements and
coordinate preservation, checks disjoint side maps, and accounts for all
29,152 v5 PINDER membership records exactly once. Maximum mmCIF write/read
coordinate displacement was **8.50e-7 Å**. All original input hashes remain
unchanged, and the original v5 partner inventory hash is identical after the
shared role-helper refactor.

Unit tests cover proper Kabsch rotations, both geometry-gate boundaries,
constant-domain false contacts, antigen-frame identity, ANARCI H/L/scFv roles,
deposited sequences with unresolved CDR coordinates, chemical-variant duplicate
protection and a three-chain structure with two logical sides. This is the
structure test; the three-chain **training loss/mask** tests belong to step 3.

## Step 2: fixed-coordinate pKAI labels

Step 1 was committed as `2b5bf72`. Step 2 remains **uncommitted**, as requested.
The final step-2 release is a separate new folder:

```text
~/_runtime/jax-Ka/pkabench/pretraining/pinder-pkai-fv-v1/labels-v3/
  manifest.json
  summary.json
  verification.json
  comparison.json.gz
  entries/<same-Fv-id>/sites.json
  entries/<same-Fv-id>/labels.json
  entries/<same-Fv-id>/meta.json
  entries/<same-Fv-id>/teacher-inputs.tar.gz
  build/...
```

The parent step-1 structures/manifest and all v1/v5 inputs are unchanged.
`labels-v1` is the superseded first attempt; `labels-v2` is the superseded
edge-case pilot. They retain their original outputs, failure logs and exact
source snapshots. Their new `attempt-result.json` receipts point to `labels-v3`.

`pkabench.fv_labels` reuses the **same installed isolated pKAI environment**,
released `pKAI()` CPU API, model weights, canonical `export_pdb()` and exact
`pkai_termini.add_termini()` code as `audits/pinder-label-v1`. Registration
freezes 3,342 input hashes, including v5 membership, all source structures and
v1 labels, evidence and pKAI model/source files. The adopted v1 NTR/CTR
conversion is preserved for mapped original/PINDER-donor sites. A recovered
RCSB chain gets true termini only where observed canonical end residues match
the full deposited polymer ends. Gaps and modified/blocked ends never create
new NTR amines.

The three teacher states are:

| State | Chains | Meaning |
|---|---|---|
| `AB` | H + L + G | Bound Fv–antigen |
| `A` | H + L | Free Fv, with H–L context retained |
| `B` | G | Free antigen |

Every `sites.json` row has `partner = A` for H/L or `partner = B` for G, plus
numeric side 0/1. Free RSA uses the entire Fv together, and interface distance
is measured across sides; H–L contacts do not make interface positives.
No atoms are added, minimised or repaired. Teacher PDB interchange uses the
existing 0.001 Å precision. The original step-1 mmCIF remains authoritative.

### Coverage and unsupported states

| Outcome | Training | Validation | Total |
|---|---:|---:|---:|
| Processed assemblies | 260 | 81 | 341 |
| All supported teacher states completed | 257 | 81 | **338** |
| Partial: unsupported PCA environment | 3 | 0 | **3** |

There are 58,100 site rows and **196,344 predictions** across the two models
and three states. Per model, counts are AB 49,035, free Fv 29,008 and free
antigen 20,129. Four free antigens have no supported pKAI sites; their state
status is explicitly `empty_no_supported_sites`, with an empty prediction
list. No dummy labels are generated.

Three recovered heavy chains contain pyroglutamate (`PCA`), for which the
released reader cannot encode `OE_PCA`:

- `7s11__fv__afbeba3fded1f87d`
- `8f60__fv__0c1c2a6b5986ca2e`
- `8f6o__fv__4954df07e8e38615`

Both models fail on their `AB` and `A` states; the free-antigen predictions
remain available. Their structures and chemistry are retained, their failed
states have no labels, and `meta.json` explicitly marks
`partial_teacher_quarantine`. These three must remain excluded from paired
supervision unless unsupported chemistry is separately resolved. This follows
v1's explicit model/state error accounting rather than silently changing PCA
to glutamine or dropping atoms.

There are also 447 site rows with incomplete functional atoms, including
missing terminal OXT. They are identified in the site metadata. Functional
availability is **not** the full gap/component/chemical eligibility policy.
Every new training/evaluation mask is disabled with
`pending_assembly_curation_step4`; no old half-Fv masks are promoted to whole-Fv
supervision. The original source evidence remains hash-pinned for later
assembly-wide curation.

### Antigen control against v1

The control is a minimum residue-heavy-atom distance **> 15.01 Å**, beyond
pKAI's 15 Å cutoff with a PDB-rounding margin. Exact coordinate/atom inventories
are checked before a comparison enters the strict control. All mapped
comparisons, including changed contexts, remain in `comparison.json.gz`.

For H–Ag inputs, the newly added chain is L, so the requested far-from-L
control applies directly. For L–Ag inputs, the newly added chain is H;
far-from-L alone cannot establish unchanged input features. Both cases are
reported separately, plus a combined far-from-**added-chain** control.

| Strict comparison, per model | Matched sites | pKAI exact | pKAI+ exact | Largest difference |
|---|---:|---:|---:|---:|
| Bound antigen, H–Ag source, far from L | 12,431 | 12,430 | 12,431 | 0.01 pKa |
| Bound antigen, either source, far from added chain | 17,059 | 17,058 | 17,059 | 0.01 pKa |
| Free antigen, identical antigen geometry | 22,177 | 22,176 | 22,177 | 0.01 pKa |

These are source-record/site comparisons, so merged H–Ag/L–Ag aliases are
reported independently. The bound far-from-added-chain control covers 313
source records. All comparisons pass the 0.01 pKa public-reporting tolerance;
p95 absolute difference is zero for both models. The single differing pKAI
site is original `4m1c__A1_P14735--4m1c__C1_UNDEFINED`, antigen ASP602, output
G559: stored v1 0.94 versus new 0.95, 39.13 Å from the recovered L chain.
The focused replay is reproducible with `scripts/fv-units/check_far_control.py`;
its inputs and result are retained under `labels-v3/build/rounding-control/`.
That replay produces **identical feature hashes and unrounded outputs** for
fresh old/new inputs: 0.9450002098083496, reported as 0.95 in both. The stored
0.94 is therefore a historical numerical/reporting difference at the 0.945
rounding boundary, rather than a change in the distant site's features. The
stored v1 label was not altered.

Near the recovered chain, changes are expected. Over all identical-antigen
bound comparisons (22,075 sites per model), absolute changes have mean/p95
0.0655/0.29 pKa for pKAI and 0.0324/0.14 for pKAI+; maxima are 7.40/3.50 pKa.
These are teacher context changes, not evidence of experimental accuracy.
The comparison accounts for 88,504 matched predictions, zero unmapped original
antigen labels, and 204 unavailable bound comparisons from the three PCA
quarantines (102 per model).

### Step-2 verification and reproduction

Independent `benchmarks/fv_label_verify.py` readback passed all 341 entries,
including archived failed-state inputs. It reverses every PDB NTR/CTR split
and residue mapping, checks every heavy atom against step 1, checks bound/free
site inventories where the teacher supports all states, and confirms H+L
together in A and G alone in B. Maximum teacher PDB displacement is
**0.000846 Å**, fully explained by canonical PDB export rounding.
The recorded verification status is `passed_with_teacher_quarantine`, with
338 complete entries and the three explicit unsupported cases above.
All frozen original input hashes remain unchanged.

Eight tests pass, covering joint-Fv free states, side distances, artificial
termini, blocked PCA ends, full atom identity and archived-state replay, plus
the existing loss-weight checks. Every Slurm job uses `--mem-per-cpu=2G`,
CPU predictors and no GPU. The final 16-shard label job was `807360`; comparison
`807377`; independent readback `807378`. The longest label shard took 1m31s;
independent readback took 1m15s. Per-entry output is four files (1,364 total),
106,059,828 bytes; teacher inputs/mappings/comparisons are packed in one archive
per entry.

For a new empty label output, set `FV_LABELS` and use
`_HPC/submission/abag-fv-step2.sbatch` phases `register`, optional `pilot`,
`work` (array 0–15), `summarize` and `verify`, with `afterok` dependencies.
The registration refuses to replace an existing label manifest.

## Pending after step 2

1. Step 3: side-aware residue tables, graph masks and all interaction losses;
   non-Ab/Ag and weight-zero identity tests.
2. Step 4: pool-v6 CDR leakage screening of either Fv chain, new residue/store
   records and packed outputs. PeSTo inputs only; GPU work on Isambard later.

No graph/loss changes, pool-v6 build, PeSTo or training were run in steps 1–2.

## Step 4: pool-v6 release (2026-11-21)

Step 3 was approved and committed as `e2df623`. Step 4 builds only into the
new `~/_runtime/abdata-v6/`; original v1, step-2 labels-v3, v5 and existing
production stores are read-only. No GPU, training or PeSTo inference is run.
All Coulson jobs use exactly `--mem-per-cpu=2G`.

The three PCA-quarantined training Fvs and their original half-Fv aliases are
dropped. Restoring those aliases would reintroduce the wrong antibody context.
The same applies to failed structural, leakage and supervision candidates.

Both antibody chains are numbered with the existing ANARCI helper. A training
Fv is excluded if either chain matches any original validation Ig or recovered
validation H/L chain under the v5 IMGT rule (CDR3 >=90% or summed CDR1/2/3 >=80%,
same H/L type; exact full-chain matches excluded). Both chains are also screened
against held-out Ig sequences, using that rule and the existing concatenated-CDR
MMseqs >=70% identity, >=80% coverage of both sequences gate. Validation is not
compared to itself. Per-chain nearest matches and MMseqs evidence are retained.
This removes 194 of the 338 labelled candidates, largely light-chain leakage;
144 pass the sequence screen. No thresholds are relaxed to recover yield.

Step-2 masks were deliberately all false. New copies are curated using the
existing long-gap and mask-all policies. Source input atom masks and full
sequence positions are mapped into H/L/G identities; recovered RCSB chains use
the existing inventory/component classifiers and saved rigid transforms. No
coordinates or missing atoms are invented. Incomplete donor atoms retain their
8 A uncertainty envelopes with the 15 A teacher exclusion distance; ambiguous
donor alternate conformers are not supervised. Component contexts are unioned.
For original contexts without saved component coordinates, nearest-component
site distances give conservative triangle-inequality lower bounds (minus
0.11 A for reporting/coordinate rounding). A context with no usable anchors
cannot certify clearance. This can discard valid sites but cannot certify a
site merely because a component was omitted. Attached components from additional
RCSB chains are conservatively included. Only records with paired, graph-mapped
interface supervision enter the pool.

41 sequence-screen survivors have no usable paired interface supervision. One
additional validation Fv, `1e6j__fv__2c5d5693c4968c89`, lacks backbone O at H:219
and is dropped. The earlier attempt and its failed shard are retained under
`attempts/pre-topology-check/`. The final release has 102 Fvs (76 train, 26 val).

| PINDER split/stratum | pool-v5 | pool-v6 |
|---|---:|---:|
| Train homo | 12,230 | 12,230 |
| Train hetero | 15,569 | 15,569 |
| Train Ab/Ag | 553 | 322 |
| Validation homo | 205 | 205 |
| Validation hetero | 466 | 466 |
| Validation Ab/Ag | 129 | 71 |

Training Ab/Ag is 76 whole Fvs, 238 unchanged nanobodies and 8 unchanged scFvs;
validation Ab/Ag is 26 whole Fvs and 45 unchanged nanobodies. pKPDB remains
56,191 training / 800 validation, byte-identical pool tables. No ranking changes
are applied to legacy rows. An Fv inherits the earliest source `min_fraction`,
all source groups, explicit antibody `side_a=0` and all known source UniProts.
The chain-quartet guard rejects intersection with any merged source group or
known UniProt; legacy string-group behavior is unchanged.

The loader resolves new Fv IDs to a curated copy under
`pretraining/pinder-pkai-fv-v1/labels-v3/entries` in the new runtime; it never
writes or inserts aliases into v1. `production_aux._scores_one` filters heavy
atoms absent from topology keys before looking up their sides, matching
`residue_geometry`.

`fv_pool` phases are `register`, `number`, `screen`, `curate`, `preflight`, `pool`,
`build`, `assemble`, `pesto-inputs`, `verify`, `package`; the Slurm wrapper is
`_HPC/submission/abag-fv-step4.sbatch`. Preflight precedes the canonical pool
build. Existing graph and four side-table builders run only on accepted Fvs.
Full PINDER assembly reuses legacy compressed records and table rows exactly,
including float bits, and adds side codes to every record. New free RSA is
computed on joint H+L; cross pairs exclude H-L contacts. `runtime/` is a complete
PINDER training runtime; its historical `training/pool-v4` path contains v6.

PeSTo inputs have 204 isolated partner PDBs in one zip: H+L jointly, and G alone.
Physical chain IDs are preserved, but residue numbers become unique graph-node
indices so the existing GPU runner maps H/L without collisions. The zip includes
original keys and both side codes. Predictions and the combined hotspot oracle
remain pending; they must be computed and verified before hotspot-masked training.

Transfer is a six-file package, with byte/hash inventory and install instructions.
The packed records.bin is fully built and verified on Coulson, but unchanged
base blocks are omitted from the transfer archive. The installer reconstructs
exact compressed bytes from the existing Isambard base store plus a shipped
delta, checks the full packed-file SHA256, rebases only the new manifest, and
links unchanged pKPDB/benchmark-val datasets. No old entries, RCSB downloads,
input store copy or failed build attempts need transferring. Code is frozen in
a separate archive and should be extracted node-local if inode pressure matters.

Chain-quartet role eligibility (before pairwise group/UniProt guards) is 317
training Ab/Ag records in v6 versus 540 in v5. All 76 training Fvs enter;
241 unchanged legacy antibody records enter. Five remaining legacy antibody
records retain v5's ambiguous-role exclusion. At fraction 0.5 the eligible
counts are 176 versus 264 (0.1: 35 vs 55; 0.75: 266 vs 416). These are eligible
records, not the number of quartets actually sampled in a batch.

Packing is split into a Slurm `assemble` plan, file-only `copy-payload` on the
Coulson file server, and Slurm `tables`/`verify`. The stopped compute-node copy
is retained in `attempts/compute-node-io`. Every source store certificate and
all files it hashes are checked; compressed blocks are concatenated unchanged,
and the complete written payload is SHA256-checked against the copied stream.
Array hashes retain their source values. Weight-normalisation means are copied
from the exact source store's manifest, preserving those legacy values too.
Only the new Fvs are numerically rebuilt. This avoids repeated decoding of the
unchanged pool across the compute node's slower filesystem connection.

Final loader smoke passed on one real mixed bucket: whole Fv
`1n64__fv__ae66cc486b25146c`, nanobody
`7apj__A1_P31749--7apj__B1_UNDEFINED`, non-Ab/Ag
`1zud__C1_P30138--1zud__A1_P30138`. Three real records load in a padded batch
of six, with nodes `(6, 2, 512, 166)` (native side chains plus backbone), sides
`(6, 2, 512)`, contacts, residue pairs, decoys, within terms, 16 residue-quartet
slots and bonded-Cys masking. One valid chain quartet is drawn. All 102 Fvs'
free residue/site masks, cross-side pairs and bound/free RSA ordering pass.
All 3,347 original input pins are unchanged; unchanged pool fields and pKPDB
pool-table bytes are checked too. Side/label regressions: 30 tests passed;
the expanded release suite (including byte-copy/readback) passes all 9 tests.

The full packed record file is 80,420,251,647 bytes for 28,863 PINDER units
(28,761 unchanged legacy + 102 new Fvs). Complete training runtime and transfer
byte/inode inventories are in `release.json` and `transfer/inventory.json`.
For the future hotspot-oracle build, pack Fv `side.npy` values as oracle side
codes; physical G/H/L chain codes are not interaction sides. No PeSTo prediction
or hotspot store has been fabricated in this step. When switching training to
this full v6 runtime, remove old v5 extra-store/manifest overrides.

Final provenance review separated the copied step-2 teacher receipts from the
curated entry's actual outputs. Preflight now preserves the prior receipts in
one archive, sets training/evaluation readiness from the accepted split, and
hashes only files materialized in the curated copy. Immutable teacher output
hashes and its original disabled flag live in `source_teacher_*` fields. For
this run, `finalize-provenance` archives the earlier receipts and refreshes the
certificate links; 576 coordinate/label/site/evidence hashes and both packed
payload hashes remain unchanged. The mixed-batch and all-Fv checks pass again
afterward. The provenance/readiness regression is included in the 9 release tests.

## Step 4 revision: pool-v6b (2026-11-21)

The reviewed v6 release is read-only. All revision outputs are under the new
`~/_runtime/abdata-v6b/`. Both versions and all step-4 code remain uncommitted.
No teacher rerun, new downloads, GPU inference, training or Isambard writes.

The Fv leak rule now drops a unit for (a) an H-chain hit under the unchanged
v5 CdrScreen or held-out concatenated-CDR MMseqs gate, (b) H and L hits to the
SAME verified reference antibody, or (c) an exact full-chain match on either
chain. Light-only similarity is allowed. The per-reference CDR hits are retained,
so independent maxima against unrelated antibodies never become a paired hit.
The paired clause overlaps (a) at the same thresholds; its unique contribution
is zero. Verified pair memberships come from the 81 reconstructed validation
Fvs and 287 held-out references with explicit SAbDab H/L or a two-chain antibody
partner. Unpaired/ambiguous references still participate in H-only and exact
screening. Validation candidates are not compared against their own cohort;
training candidates use validation plus held-out references, as in v6.

Among 338 fully labelled Fvs, the unique sequence exclusions are 15 H-similarity
hits (14 held-out, one validation) and two additional exact-L held-out matches.
There is one paired validation hit, already among those H hits. Exact full-chain
matches affect three units total: that validation H+L match and the two held-out
L matches. The three PCA-quarantined units remain separate exclusions. H results
are asserted identical to v6 for every candidate and reference population.
321 units pass sequence screening, rescuing 177 from v6's sequence gate.

The original 41 no-supervision exclusions and the missing-O exclusion remain.
The 41 have a disjoint final-blocking-stage audit:

| Cause | Original 41 | Additional rescued candidates |
|---|---:|---:|
| Non-protein entities contaminate sequence inventory, failing the global canonical-sequence check | 33 | 115 |
| Component masks block the last otherwise usable interface sites | 5 | 3 |
| Gap masks block the last interface sites | 3 | 1 |

The inventory problem is a preparation bug: RCSB author-chain selection also
selects water/ligand label chains sharing that author ID. Those entities then
enter `sequences` as observed-only X strings. These exclusions do not establish
poor protein geometry or biological implausibility. This revision deliberately
keeps the preparation/mask behavior fixed so the leak-rule comparison is isolated;
the bug remains unresolved. Diagnoses and offending entity evidence are in
`work/no-supervision-causes.json`. The original 41 are explicitly asserted to
remain excluded. One original validation Fv still lacks O at H:219 (`1e6j`).

One newly admitted training Fv, `7jgj__fv__aa211c906c1032b9`, has 1,707 residues
and is excluded by the existing loader's 1,536-residue capacity. No new model
bucket or antigen cropping is introduced. Provisional pools/encoded records
are preserved in `attempts/pre-capacity/`; the final 57 new records reuse those
encoded bytes. The final release contains 159 Fvs: 125 train, 34 validation.

| PINDER split/stratum | v5 | v6 | v6b |
|---|---:|---:|---:|
| Train homo | 12,230 | 12,230 | 12,230 |
| Train hetero | 15,569 | 15,569 | 15,569 |
| Train Ab/Ag | 553 | 322 | 371 |
| Validation homo | 205 | 205 | 205 |
| Validation hetero | 466 | 466 | 466 |
| Validation Ab/Ag | 129 | 71 | 79 |

PINDER totals: 28,170 train / 750 validation. pKPDB remains 56,191 / 800;
its monomer/homomer/heteromer counts and table bytes are unchanged. Chain-quartet
role eligibility is 366 (v5 540; v6 317), including all 125 training Fvs and
241 unchanged legacy antibody units. Fraction 0.5: 188 (v5 264; v6 176).

Only the 57 newly accepted Fv graph/auxiliary records are built; all 102 v6 Fvs
and all 28,761 non-Fv records are reused. The full index has 28,920 records.
The revised side tables copy unchanged rows bit for bit. PeSTo inputs are 318
partner views: H+L jointly and antigen alone for each of 159 accepted Fvs.

The v6b artifact is intentionally delta-only on Coulson: a full records.bin is
not duplicated. `seal-delta` checks all source store certificate hashes, hashes
the planned full concatenation, and writes only non-base compressed records.
The installer reconstructs records.bin on Isambard and checks its SHA256.
The loader smoke uses three exact release blocks in a real, independently
verified small packed store, with the full release's bucket capacities and
normalisation; it does not mock ProductionStore or the production loader.
All accepted Fv masks/RSA/pairs are checked against their actual source records.
The entire v6 comparison tree's file sizes/mtimes are checked against registration,
and source input hashes are checked again before publication.

Revision phases: `register-v6b`, `screen-v6b`, `curate-v6b`, `preflight`,
`capacity`, `pool`, `build-new`, `assemble`, file-only `seal-delta`, `tables`,
`pesto-inputs`, `verify`, `package`. The Slurm wrapper now defaults to v6b;
all allocations remain CPU-only with exactly 2G per CPU. The transfer package
uses `training-v6b.tar.zst`, `code-v6b.tar.gz`, `pesto-inputs.zip`, `INSTALL.md`,
`inventory.json` and `SHA256SUMS`. Extract code node-local to limit scratch inodes.

Final v6b checks pass: all 36 side/label/release regression tests, all 159 Fv
side masks/cross pairs/RSA ordering checks, 3,353 original input pins, and the
v6 comparison inventory (all 1,123 files unchanged in size/mtime). The mixed
production-loader batch uses newly rescued `1a14__fv__f1801e2774cac270`, nanobody
`5foj__B19_P18474--5foj__A19_UNDEFINED`, and non-Ab/Ag
`6cfw__A1_I6UQL5--6cfw__B1_I6UZU1`: three real records padded to four,
nodes `(4, 2, 640, 166)`, sides `(4, 2, 640)`, bonded-Cys masking, residue pairs,
decoys/within terms, 16 residue-quartet slots and one valid chain quartet.

The delta is 1,081,823,705 bytes. Its reconstruction recipe certifies
80,656,440,914 packed bytes for the full 28,920-record PINDER store. All source
store files were checked against their SHA256 certificates before computing
that planned concatenation. No full packed-file copy was made in v6b on Coulson.
Source FV/PINDER targets are unchanged; no PeSTo scores are fabricated.

## v6c: protein-entity evidence projection

The v6b donor evidence expanded an author chain into every associated label
chain, including water and ligands. `fv_pool.rcsb_evidence` now intersects both
the donor and selected label-chain sets with `_entity_poly.type = polypeptide(L)`
using atom-site entity IDs. The complete raw environment is still passed to
component classification; sulfate and other components remain masking evidence.
No component-distance, gap, topology, capacity or sequence-screen thresholds change.
The regression fixture includes both water and sulfate sharing the donor's author
chain and checks protein-only sequence evidence, retained sulfate coordinates and
protein-only distance anchors. A second test excludes D-polypeptide and RNA.

The read-only steps 1–4 audit covers all 341 assembled entries, including all 280
RCSB-derived Fvs. Donor label selection differs in 159 entries and selected distance
anchors in 199. Step 1 groups author chains but filters amino-acid residues;
its declared sequences come from polymer entities. Step 2 intersects author-linked
entities with `entity_poly`; all actual donor terminal-reference sequence sets
are identical to a strict L-polypeptide selection. Five raw antigen sources have
free canonical amino-acid ligands (5x2m–5x2q); none were written or matched as fitting
anchors, and the old/new fitting transforms are bit-identical to the recorded
transforms. Steps 1–2 structures and teacher labels are therefore unchanged.
Step 3 reads assembled H/L/G atoms and explicit sides. The component classifier
uses its supplied label set and has no separate author-only projection.

The new release is `/home/coulson/oc/lina4225/_runtime/abdata-v6c`; v6 and v6b are
read-only comparison trees. Its screen is copied byte-for-byte from v6b
(SHA256 `3ce7cdf8c7b295af2980b92a0614ff7971aaa4217b9b0d68afb1cbfe42253fb7`):
15 heavy similarity drops plus two additional exact-light-chain drops, 17 unique
sequence exclusions; the paired H/L clause and one exact H/L reference overlap
the heavy rule. Light-only CDR similarity remains allowed. Three PCA-quarantined
Fvs stay dropped, without restoring their half-Fv aliases.

All 148 previously inventory-bugged Fvs now have canonical protein-only sequence
evidence. Of these, 133 enter the release (100 train, 33 validation). The remaining
15 fail component masks (8), gap masks (5), paired interface teacher coverage (1),
or incomplete backbone atoms (1). All 159 previously usable v6b Fvs are retained,
giving 292 Fvs (225 train, 67 validation). Across all 321 sequence-pass candidates,
29 fail: component masks 16, gap masks 9, paired labels 1, topology 2 and capacity 1.
The topology exclusions are 1e6j (H:219 missing O) and 2j88 (L:41 missing C/O).
The unchanged 1,536-residue production limit excludes 7jgj (1,707 residues).

| PINDER stratum | v5 train / val | v6b train / val | v6c train / val |
|---|---:|---:|---:|
| Ab/Ag | 553 / 129 | 371 / 79 | 471 / 112 |
| hetero | 15,569 / 466 | 15,569 / 466 | 15,569 / 466 |
| homo | 12,230 / 205 | 12,230 / 205 | 12,230 / 205 |
| Total | 28,352 / 800 | 28,170 / 750 | 28,270 / 783 |

pKPDB is byte-identical throughout: monomer 27,052/293, homomer 24,273/319,
heteromer 4,866/188 (train/validation). All Fv rows have `side_a`, `uniprots`
and merged source groups. Existing PINDER-derived Fv blocks are reused (56);
all accepted RCSB-derived Fv feature records are rebuilt (236), retaining the
unchanged teacher labels and structure bytes. The 28,761 unchanged legacy records
are reused as opaque compressed blocks. The full reconstructed PINDER store has
29,053 records. No full packed binary is duplicated on Coulson: the delta and
verified reconstruction recipe are packaged for Isambard.

The wrapper defaults to v6c. New phases are `register-v6c`, `audit-v6c`,
`curate-v6c` and `recovery`; numerical phases use CPU-only Slurm with exactly
`--mem-per-cpu=2G`. The audit uses the original step-1 Gemmi environment to
reproduce its fitting anchors. PeSTo inputs contain two partners per Fv:
A = H+L together, B = antigen, physical chains retained. No GPU inference,
teacher rerun or training is performed. Transfer consists of six files:
`training-v6c.tar.zst`, `code-v6c.tar.gz`, `pesto-inputs.zip`, `INSTALL.md`,
`inventory.json`, `SHA256SUMS`; code should be extracted node-local.

Final v6c verification: all 38 side/label/release tests pass. Every accepted Fv's
free residue/site masks, side partition, cross pairs and bound/free RSA ordering
are checked against its actual encoded record (292 entries). The production
loader reads recovered `1mvu__fv__0986fbf745bf2ff9`, nanobody
`5g5x__A1_O29915--5g5x__B1_UNDEFINED` and non-Ab/Ag
`5yl9__A1_P15423--5yl9__A2_P15423` in one batch, three valid records padded to 12,
nodes `(12, 2, 256, 166)`, sides `(12, 2, 256)`. It exercises bonded-Cys masking,
residue pairs, decoy/within terms, 16 residue-quartet slots and one valid chain
quartet. The full release's capacities and normalization are used, with a real
three-record packed store; the full binary is separately checksum-certified.
All 3,361 source pins and both old release inventories pass unchanged.

Chain-quartet eligibility (training Ab/Ag) is 540 in v5, 366 in v6b and 466 in
v6c; all 225 training Fvs are eligible, alongside 241 unchanged legacy Ab/Ag
records. Five unchanged ambiguous-role Ab/Ag records remain excluded. Eligibility
at training fractions 0.1/0.5/0.75/1.0 is 47/237/372/466 in v6c (v6b:
36/188/299/366; v5: 55/264/416/540). The decrease from v5 reflects merging
half-Fv aliases and scientific exclusions, not missing Fv side or UniProt metadata.
PeSTo preparation produces 584 partner inputs for 292 Fvs, with no predictions.
The delta is 1,556,969,446 bytes; reconstruction certifies 81,131,586,655 packed
bytes for 29,053 PINDER records. All source-store certificate file hashes were
checked before hashing the complete planned concatenation.
