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

## Deliberately pending

1. Step 3: side-aware residue tables, graph masks and all interaction losses;
   non-Ab/Ag and weight-zero identity tests.
2. Step 4: pool-v6 CDR leakage screening of either Fv chain, new residue/store
   records and packed outputs. PeSTo inputs only; GPU work on Isambard later.

No graph/loss changes, pool-v6 build, PeSTo or training were run in steps 1–2.
