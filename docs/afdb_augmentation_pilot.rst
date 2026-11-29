AF-derived native-scope geometry pilot
====================================

The implementation covers native v7 PINDER, pKPDB and SAbDab owners. It
creates alternative geometry, not experimental apo structures or new pKAI
labels. All current native units remain eligible independently of whether
an AF alternative is available. Missing or unqualified views fall back to
native geometry. Full releases and training activation require the user's
review; the implemented build command refuses samples larger than 300 units.

The 2026-11-26 evidence is under
``_runtime/af-alt-store-plan-20261126``. Scientific work ran on Coulson AMD
CPU nodes, off comp1400; no GPU or Isambard compute allocation was used.
Existing source data was retrieved from Isambard read-only.

Native units and prediction identity
------------------------------------

``afdb_v7_census.py`` freezes all 90,320 current owners, their native context
hashes, physical chains, observed sequences, biological sides and existing
AF accession candidates. Deposited CIF accession annotations are only
candidate mappings. ``afdb_v7_pdbe.py`` adds packed, pinned PDBe metadata
for full-Fv contexts whose local source annotations are absent. Unqueried
accessions, missing mappings, API errors and confirmed model absence remain
different states. A candidate accession is never counted as a qualified view.

SAbDab's antibody unit is its complete retained Fv: paired VH/VL where
present, with source-declared single-domain/scFv handling. Constant domains
are outside that unit. The adapter neither truncates the Fv to CDRs nor
adds unresolved internal residues or new chemical termini. H/L remain one
biological side; all retained antigen chains form the other. pKPDB's
site-only units preserve their actual native assembly rather than acquiring
an invented two-partner partition. A published-component label alone is
not proof of a physical antibody/antigen chain assignment.

``afdb_models.py`` reuses a shared packed donor cache and existing zipped
source models. Predictions bind accession, actual model identity/version,
coordinate SHA256 and available prediction-tool provenance. The historical
archive contains canonical AFDB models and community ColabFold submissions;
the latter retain explicit community identities. For new API results,
canonical UniProt models precede community submissions. Unresolved multiple
fragments remain held instead of being silently selected. API calls are
paced at two requests per second in this client, with bounded retries and
backoff for HTTP429; this is not a claim about an official service quota.

Geometry and quality
--------------------

``afdb_native.py`` verifies native input pins, atom context, residue types,
chain sequences and node order. It replays ordinary PINDER, full-Fv PINDER,
SAbDab packed native frames and pKPDB native assembly selection separately.

``afdb_augmentation.py`` uses semi-global BLOSUM62 alignment and a native-frame
Kabsch fit. General-chain defaults retain the historical 95% identity and
90% native coverage requirements. Identified antibody chains require exact
observed-sequence identity and coverage. In pKPDB contexts with an antibody
component but unresolved chain roles, proposed chain substitutions also use
that conservative exact-sequence rule. This does not claim those component
labels identify antibody chains. Until those biological roles are proved,
the entire site-only assembly must qualify together; partial substitutions
cannot accidentally replace H while retaining a native L. The four accepted
pilot units in this category already satisfy that complete-assembly rule.

Unmatched native residues can retain crystal atoms under the explicitly
named legacy-fill policy; reject-fill is available for comparisons. Fills
have unknown predicted confidence, not pLDDT100. Mismatched residue types
retain only compatible backbone/CB atoms under the native name; glycine
never receives a fictitious CB. All views declare ``sidechain_ready=false``.
These records are not an all-atom reconstruction or alternate MaSIF cache.

Mapping receipts retain aligned residue pairs, sequence hashes, transforms,
confidence summaries, fills and mismatches. Geometry checks reject broken
native peptide connections and severe nonbonded clashes. For paired free
views, checks apply within each biological side: a valid bound Ab/Ag pose
is not required after those sides are separated. H/L and multichain-antigen
internal contacts are preserved. If one required antibody domain fails,
the entire Fv stays native. Native-Fv/predicted-antigen mixtures are named
explicitly. No RMSD cutoff or local surface-preservation gate is applied.
The checks do not prove thermodynamic or biological accessibility.

Packed storage and loader contract
----------------------------------

Source-qualified view releases reuse ``augmentation_store.ReleaseWriter``
and ``AugmentationStore``: independent compressed records in bounded 2GiB
shards, compact indexes, immutable publication manifests and verification.
Compression level1 follows the existing training I/O preference. A view
belongs to its existing owner and does not create another sampled unit.
Source precedence and the frozen SAbDab-authoritative roles remain unchanged.

``production_alt.ReleaseSideStore`` adapts the packed releases to the
existing alternate loader. ``production_native.augmentation_guard`` schema2
binds the native recipient/context, frozen membership, mapping receipt,
actual donor artifacts and frame digest. Predictions do not acquire invented
experimental split roles. Shared model artifacts across native roles are
reported; native split membership remains authoritative. Schema1 checks for
historical experimental donors retain their existing behavior. Typed AF
views cannot use a schema1 receipt to bypass prediction checks.

``source_from_manifest(manifest, alternate=...)`` configures source-specific
views explicitly. All existing defaults remain native. Paired SAbDab and
PINDER views use the biological-side map. pKPDB exposes ``geometry_views``
separately: its ordinary supervised ``load`` output remains native even
when views are configured. No training objective is added. Sidechain-feature
inputs are rejected because these views are backbone-only.

Pilot and evidence
------------------

``afdb_v7_pilot.py`` freezes 100 units per source using mutually exclusive
role/type/size/availability strata and records population weights. Donors
are fetched once. The pilot writes packed native controls and candidate
views, with stage timing and explicit failures. Worker replays use 24 of
the same qualified units three times and require identical frame digests.
``afdb_v7_qualify.py`` reads every candidate through the actual source
loaders, checks unchanged native targets/masks, validates defaults-off
equivalence and confirms deliberately bad receipts fall back to native.
Pilot manifests remain inactive and do not replace production manifests.

The final 300-unit run produced 59 PINDER, 54 SAbDab and 36 pKPDB views,
with zero unresolved processing errors. All 149 passed loader qualification;
all 300 native controls passed. SAbDab's 54 views retained the complete native
Fv and varied the antigen; no antibody-side prediction qualified. One donor
accession remains explicitly held for model/fragment ambiguity.

``afdb_v7_report.py`` separates weighted coverage/storage projections, CPU
scaling and the remaining HTTP request budget. The sample is deliberately
stratified, so raw pass percentages are not full-pool prevalence estimates.
The measured pilot payload is approximately503MB across three six-file
working stores. The provisional weighted full payload is167GB, approximately
79 payload shards plus small metadata files. Current production capacities
fit every qualifying pilot view. None of these projections is a completed
full-pool release or a guarantee of coverage.

Authorised full release
-----------------------

The user authorised full construction after reviewing the pilot on
2026-11-26. ``benchmarks/afdb_v7_release.py`` is the separate scalable driver;
the pilot's 300-unit guard remains intact. The current run is under
``_runtime/afdb-v7-release-v1/run`` and does not activate training.

Preparation pins all 90,320 native owners, native query/label inputs, role
and context correspondence, source code and model dependencies. Model
acquisition has cached and new phases. Dependency-complete native units can
build while the paced API acquisition continues. Transient fetch errors get
two additional bounded passes; unresolved errors hold dependent builds
rather than being reported as absent AF structures.

Bounded CPU workers compress frames once. ``ReleaseWriter.add_encoded``
validates their framing and identity before appending them; full verification
still checks every frame. Worker shards checkpoint independently and can
recover if interrupted between publication and completion of the outcome
audit. Native controls are not duplicated for the entire dataset.

Finalisation adopts immutable worker payloads and checks every view against
its native context, membership, mapping receipt and model provenance using
the actual augmentation guard. Processing errors hold final publication.
The final routing overlays retain native records and sampling weights and
remain inactive. ``completion.json`` is the final run marker; while running,
``python _runtime/afdb-v7-release-v1/status.py`` reads the bounded progress
and completion receipts without loading scientific tensors.

All full-run jobs use Coulson's AMD CPU partition with 2GiB per allocated
CPU, excluding comp1400. Up to 96 requested CPUs perform geometry work;
the model acquisition client uses a small separate CPU allocation. The
snapshot and scalable canary passed 52 regression tests and reproduced all
149 qualified pilot views before the full build was dispatched.

Alternate-geometry teacher pilot
--------------------------------

``benchmarks/afdb_v7_pkai_pilot.py`` reconstructs all-heavy teacher inputs
from the immutable view receipts, native inputs and cached donor CIFs.
It applies the stored residue correspondence and rigid transform without
refitting. Native identity, donor bytes, mapping receipts, residue provenance
and the complete released backbone must match before prediction.

The teacher operates on the separated biological A/B assemblies for PINDER
and SAbDab, retaining H/L and multichain antigens within their assigned side.
It uses the composed assembly for site-only pKPDB views. The artificial
1000-Angstrom graph separation is never used as a teacher assembly, and no
predicted bound AB state is invented for paired views.

Missing heavy atoms and missing OXT at declared true C termini trigger the
existing PDB2PQR completion protocol (PARSE, nodebump, noopt). That protocol
checks atom identities and restores every observed coordinate exactly.
Before completion, AF donor OXT at a formed same-chain peptide bond is
removed and recorded: a fragment donor's terminal oxygen is chemically
incompatible with an internal residue followed by native-filled residues.
This exception applies only to AF-identical donor atoms, not native atoms
or oxygen at broken segment ends. Backbone coordinates remain exact.
These prepared teacher contexts are recorded separately from the unchanged
backbone-view release. True termini come from the existing native source
policy; intentional antibody constant-domain exclusions do not become new
C-terminal teacher sites.

The isolated, pinned CPU teacher produces pKAI and pKAI+ predictions. Its
default native request remains AB/A/B; an explicit assembly inventory allows
the alternate pilot to request only the actual free sides or site-only
assembly. Outputs, prepared PDBs and provenance are packed with zstd level 1.
There is no per-unit persistent directory layout.

This bounded pilot is under ``_runtime/afdb-v7-pkai-pilot-v1/run-v2``. It samples
eight size quantiles per source and recomputes one native control per source.
This is a feasibility and timing sample, not a random coverage estimate.
Obtaining finite teacher predictions does not qualify them for training:
alternate gap/component environment masks, preparation-quality checks and
loader integration remain explicit pending work. Native labels, pool
membership, losses and training activation remain unchanged.

The first pilot obtained predictions for 23/24 views. The remaining pKPDB
example (4o9g) exposed the internal donor OXT case above: PDB2PQR interpreted
it as a chain end and renamed part of the chain, triggering the existing
atom-identity guard. The corrected preparation is tested and published as
a separate pilot; the original receipts and failure remain available.

The corrected pilot completed on Coulson comp0652: 24/24 teacher requests
succeeded (eight per source), covering 2,786 sites per model. Its packed
records passed full verification and 28 regression tests passed. Preparation
removed four internal donor OXT atoms, completed 11 biological assemblies
and added 153 heavy atoms across the alternate inputs. One native control
per source was also predicted with the same protocol. The corrected run
took 17.45 seconds with eight workers after the initial pilot warmed caches;
that is not an independently validated full-pool runtime estimate. The
54,917-view release has not been bulk-labelled by this pilot.

Full alternate teacher annotation build
--------------------------------------

The user authorised the full annotation run after reviewing the 24-view
pilot and the estimate of 1--2 hours with 128 workers, excluding queue time.
``benchmarks/afdb_v7_pkai_release.py`` implements this separate release under
``_runtime/afdb-v7-pkai-release-v1/run``. It preserves the pilot's scientific
protocol, copies all native owner roles and contexts from the completed AF
release, audits the distinct native input pins, and freezes source code and
teacher models before construction. It does not redefine current pools.

There are two jobs with 64 single-threaded workers each on comp0651 and
comp0652, plus one controller CPU per job. The jobs request 2 GiB per CPU;
comp1400 is excluded. Other preparation jobs occupied the two target nodes
when this build was submitted, so annotations queue until resources permit.

Size-balanced inventory shards contain at most 1,000 owners each. Workers
compress each output once at zstd level 1, and the controller checkpoints
independent indexed records. A conservative memory estimate limits the
number of simultaneously active large structures. Scratch teacher files
are temporary on the compute node, with no persistent per-unit directory
layout. Restarting a job validates committed records and resumes missing
owners. Biological assemblies exceeding the existing PDB teacher format's
residue-number capacity are explicitly withheld, not split into chains.

After both jobs succeed, finalisation adopts worker payloads without copying
them. It verifies all frames, both models, the biological A/B grouping,
native identities, source roles, view frame hashes and prepared PDB hashes.
Preparation failures remain explicit records and are collected in
``withheld.parquet`` for review. Publication means annotation bytes and
ownership are verified; training masks, loader integration and activation
remain pending. ``completion.json`` is the final marker. The bounded
``_runtime/afdb-v7-pkai-release-v1/status.py`` reads progress without loading
scientific tensors.

Repaired-v7 SAbDab AF refresh
-----------------------------

The user authorised a refresh against ``sabdab-v7-repair-v2``. This pool
retains all 4,719 original SAbDab owners and admits another 812, for 5,531.
The original AF and teacher releases remain immutable. The refresh is
under ``_runtime/afdb-v7-repair-refresh-v1/run-v2`` with the ``code-v3`` snapshot.

``pkatrain.afdb_repaired`` reads the selected full, sidechain-only or native
fallback frame and the actual repaired graph. Native fallbacks join their
byte-identical original prepared frame and teacher record. Other tiers use
their canonical source-position keys, including modelled short-gap residues.
Chain sequences and counts are derived from actual atoms, not the pre-repair
chain-count fields retained in provenance metadata. Biological H/L and
multichain antigen sides remain unchanged. True teacher termini come from
the selected repaired context, not an earlier prepared record.

Preflight checks every owner's coordinate hash, graph array digest, published
role, query residue/group ordering and default rebuilt-site exclusions.
The census retains every original per-chain accession candidate from the
authoritative census, including its PDBe extensions. It also pins the
deposited accession-mapping cache and reads annotations for new units from
their original source CIFs. PDBe metadata was fetched for 521 new PDB
parents. Of 1,082 required accession records, 1,036 were cached and 46
required new donor lookups. There is no new AF inference. Geometry policies and exact
antibody identity qualification retain the existing AF protocol.

The actual admitted tier counts are 3,986 full, 1,539 sidechain-only and six
native fallback contexts. All 5,531 passed native-context preflight. The
source and storage regression checks passed 68 tests. A size/role/tier
canary including new owners and 20 previously qualified AF units gates the
full eight-shard build. Up to eight
16-worker CPU jobs use comp0651/comp0652; comp1400 is excluded. The subsequent
pKAI/pKAI+ stage labels only the newly verified SAbDab AF frames, with native
rebuilt-query exclusions recorded alongside them.

PINDER/pKPDB membership, sampling tables and native source manifests are
byte-identical to their original counterparts. Their AF payloads and teacher
stores remain shared immutable dependencies. Their original per-frame
membership receipts are retained, with a separate source-equivalence audit;
the refresh does not forge a new membership hash inside old frames.
SAbDab frames bind the repaired pool membership and actual repaired contexts.

Finalisation verifies view identities and query masks, teacher assembly
grouping, model pins, label/site identities and prepared teacher input hashes.
The combined candidate and routes remain inactive. Alternate environment
masks and training-loader integration still need qualification; publishing
teacher values does not activate or qualify a training recipe. The bounded
``_runtime/afdb-v7-repair-refresh-v1/status.py`` reports durable stage receipts.

The initial ``run`` is superseded. It passed native-context checks but
omitted the original PDBe accession extension, which caused a canary
coverage regression. Its downstream jobs were stopped without activation.
``run-v2`` reuses its byte-pinned native-context audit, restores the complete
accession layer, and explicitly tests candidate preservation before AF
construction. Earlier outputs and the supersession receipt remain intact.

The corrected refresh completed and verified on 2026-11-29. Of 5,531 native
owners, 3,217 yielded AF views: 2,720 retained AF coverage from the old
release, 493 were newly admitted owners and four were existing owners
without a previously qualifying AF view. Another 180 formerly qualifying
AF views no longer pass against the repaired context (135 geometry failures,
45 without a qualifying prediction). All underlying native owners remain
in the repaired pool. The net AF coverage increase is 317 views.

pKAI/pKAI+ predictions succeeded for 3,212 views, covering 329,181 sites per
teacher. Five teacher preparations remain explicitly withheld: four
PDB2PQR completion failures and one chain-remapping identity failure. Their
records are retained in ``withheld-annotations.parquet``. Native default
exclusions match the repaired pool: 14,099 training queries and 1,550
validation queries remain excluded by the rebuilt/modelled-site policy.

The new SAbDab view payload is 10,411,588,700 bytes in eight files; teacher
annotations are 218,712,023 bytes in another eight files. Both use zstd
level 1. Shared PINDER/pKPDB payloads are not copied. The complete AF
catalogue now has 55,234 views, with teacher predictions for 54,853.
All corrected compute stages exited successfully. ``completion.json``,
``candidate.json`` and ``refresh-comparison.json`` provide the final inactive
release, source routes and coverage/storage audit. Model training, transfer
and activation were not performed.
