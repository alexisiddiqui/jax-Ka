# 10 — Whole-Fv Ab/Ag units

Status: **step 1 complete; stopped before labels or training changes** (2026-11-21).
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

## Deliberately pending

1. Step 2: fresh pKAI labels for bound H+L+Ag, free H+L and free Ag; far-from-L
   antigen label comparison against v1.
2. Step 3: side-aware residue tables, graph masks and all interaction losses;
   non-Ab/Ag and weight-zero identity tests.
3. Step 4: pool-v6 CDR leakage screening of either Fv chain, new residue/store
   records and packed outputs. PeSTo inputs only; GPU work on Isambard later.

No part of steps 2–4 was run by the step-1 workflow.
