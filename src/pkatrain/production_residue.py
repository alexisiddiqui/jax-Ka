"""Per-residue burial and residue contact edges on all-residue tokens (2026-10-19, user: "Build the full per-residue
bound/free RSA table for all PINDER complexes, then train burial on all residues and burial + residue edges on the default
recipe, seed 17").

Table residue-rsa-v1 (<pinder output>/residue-rsa-v1, every manifest record; `python -m pkatrain.production_residue build`
under scripts/sqfs_run.sh; definitions of residue-edges-v1/residue_pairs.py, which it reproduces on the shared complexes):
  rsa.npy        (nodes, 2) float32 relative SASA: column 0 bound (AB together), column 1 free (each chain alone); biotite
                 Shrake-Rupley, ProtOr radii, 100 points, Tien et al. 2013 maxima; NaN for a node without heavy atoms
  chain.npy      (nodes,) int16 physical chain code (0, 1, ... in sorted chain-id order)
  side.npy       optional interaction side code; when present, free RSA and pairs are per side, not per chain
  offsets.npy, ids.json
  pair_offsets.npy, pair_i.npy, pair_j.npy (int32 node indices, i < j, different chains), pair_d.npy (float32 minimum
                 heavy-atom distance, every cross-chain pair <= 10 A in the bound complex)
  verification.json
Graph nodes = load_topology(AB.cif.gz, gap cap, frozen disulfides) keys, asserted equal to the store's node count.

--residue-burial (all-residue tokens, AuxEngine burial): on PINDER the burial head scores every residue token (side-chain
rows) of the free branch against 1 - clip(rsa_free) (cross-entropy, aux weight), replacing the query-site burial term;
pKPDB keeps its query-site burial (no per-residue RSA there).
--residue-edge-weight W: aux_redge, a symmetric pair scorer on layer-normalised residue tokens (features z_a * z_b,
|z_a - z_b|; GELU hidden layer of width W_model), trained on both branches with the residue-edges-v1 recipe: per training
complex 256 pairs of surface residues (free RSA >= 0.1) on different chains, half from the contacts, half uniform over all
surface cross pairs; soft target min(1, exp(-(d - 4) / 3)) within 10 A, else 0; loss = (free BCE + bound BCE) / 2 +
BCE(free logits, sigmoid(stop_gradient(bound logits))) (Siamese distillation), per complex then over complexes, x W.
Every complex counts (no crystallisation-pH requirement: pH conditioning added nothing, 2026-10-14) and there are no
charge features. Validation sources carry the RSA (scoring) but no sampled pairs.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pkabench.runtime import atomic_json, digest
from .production_graphs import ProductionStore, output, read

TABLE = "residue-rsa-v1"
CUTOFF_A = 10.0
SURFACE_RSA = 0.1
PAIRS = 256
SALT = 4099
MAX_ASA = {"ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167, "GLN": 225, "GLU": 223, "GLY": 104, "HIS": 224, "ILE": 197,
           "LEU": 201, "LYS": 236, "MET": 224, "PHE": 240, "PRO": 159, "SER": 155, "THR": 172, "TRP": 285, "TYR": 263, "VAL": 174}
W = {}


def soft(distance): return np.minimum(1.0, np.exp(-(np.asarray(distance, float) - 4.0) / 3.0)).astype(np.float32)


# ---------------------------------------------------------------- table
def _init(store_path): W["store"] = ProductionStore(Path(store_path))


def _one(cid):
    from jaxpropka.topology import load_topology
    from .gqt_paired_pinder import _read_cif_gz, residue_sides
    from .production_graphs import PINDER, source
    root = Path(os.environ["PKABENCH_RUNTIME"]); atoms = _read_cif_gz(source(root, f"{PINDER}/entries/{cid}") / "AB.cif.gz")
    topology = load_topology(atoms, gap_policy="cap", freeze_disulfides=True)
    keys = topology.keys; n = int(W["store"].raw(cid)["nodes"].shape[0])
    if n != len(keys): raise AssertionError((cid, "topology keys differ from graph nodes", n, len(keys)))
    sides = residue_sides(topology, source(root, f"{PINDER}/entries/{cid}"))
    return cid, *residue_geometry(atoms, keys, sides), sides


def residue_geometry(atoms, keys, sides=None):
    """Bound/free RSA and contacts; free units are sides when provided, chains otherwise."""
    import biotite.structure as struc
    from scipy.spatial import cKDTree
    n = len(keys)
    lookup = {(k.chain, k.number, k.insertion): i for i, k in enumerate(keys)}
    heavy = atoms[(atoms.element != "H") & (atoms.element != "D") & ~atoms.hetero]
    node = np.array([lookup.get((str(c), int(r), str(i).strip()), -1) for c, r, i in zip(heavy.chain_id, heavy.res_id, heavy.ins_code)], np.int64)
    heavy = heavy[node >= 0]; node = node[node >= 0]
    chain = np.unique(np.array([k.chain for k in keys]), return_inverse=True)[1].astype(np.int16)
    unit = chain if sides is None else np.asarray(sides)
    if unit.shape != (n,): raise ValueError("one side code per residue required")
    names = {}
    for i, r in zip(node, heavy.res_name): names.setdefault(int(i), str(r))

    def rsa(selection):
        total = np.zeros(n); idx = node[selection]; out = np.full(n, np.nan, np.float32)
        np.add.at(total, idx, np.nan_to_num(struc.sasa(heavy[selection], vdw_radii="ProtOr", point_number=100)))
        for i in np.unique(idx): out[i] = total[i] / MAX_ASA.get(names[int(i)], 200)
        return out
    bound = rsa(np.ones(len(heavy), bool)); free = np.full(n, np.nan, np.float32)
    groups = heavy.chain_id if sides is None else unit[node]
    for c in np.unique(groups):
        m = groups == c; part = rsa(m); rows = np.unique(node[m]); free[rows] = part[rows]
    tree = cKDTree(heavy.coord.astype(np.float64)); ap = tree.query_pairs(CUTOFF_A, output_type="ndarray")
    a, b = node[ap[:, 0]], node[ap[:, 1]]; cross = unit[a] != unit[b]
    d = np.linalg.norm(heavy.coord[ap[cross, 0]] - heavy.coord[ap[cross, 1]], axis=1); a, b = a[cross], b[cross]
    lo, hi = np.minimum(a, b), np.maximum(a, b); key = lo * n + hi
    uniq, inv = np.unique(key, return_inverse=True); mind = np.full(len(uniq), np.inf); np.minimum.at(mind, inv, d)
    return np.stack((bound, free), axis=1), chain, (uniq // n).astype(np.int32), (uniq % n).astype(np.int32), mind.astype(np.float32)


def build(root, workers=70, limit=None):
    root = Path(root); manifest = read(output(root, "pinder") / "manifest-v1.json"); ids = [r["id"] for r in manifest["records"]][:limit]
    out = output(root, "pinder") / (TABLE + ("-smoke" if limit else "")); out.mkdir(parents=True, exist_ok=True); began = time.time()
    with Pool(workers, initializer=_init, initargs=(manifest["store"],)) as pool: done = pool.map(_one, ids, chunksize=4)
    offsets = np.cumsum([0] + [len(r[1]) for r in done]).astype(np.int64); pair_offsets = np.cumsum([0] + [len(r[3]) for r in done]).astype(np.int64)
    rsa = np.concatenate([r[1] for r in done]); np.save(out / "rsa.npy", rsa); np.save(out / "chain.npy", np.concatenate([r[2] for r in done]))
    np.save(out / "offsets.npy", offsets); np.save(out / "pair_offsets.npy", pair_offsets)
    for k, name in ((3, "pair_i"), (4, "pair_j"), (5, "pair_d")): np.save(out / f"{name}.npy", np.concatenate([r[k] for r in done]))
    atomic_json(out / "ids.json", ids); files = ["rsa.npy", "chain.npy", "offsets.npy", "ids.json", "pair_offsets.npy", "pair_i.npy", "pair_j.npy", "pair_d.npy"]
    side_table = any(r[6] is not None for r in done)
    if side_table:
        np.save(out / "side.npy", np.concatenate([r[2] if r[6] is None else r[6] for r in done]).astype(np.int16)); files.append("side.npy")
    summary = {"version": TABLE, "definition": __doc__.split("\n\n")[1].replace("\n", " "), "structures": len(ids), "nodes": int(offsets[-1]),
               "pairs_10A": int(pair_offsets[-1]), "nan_free": int(np.isnan(rsa[:, 1]).sum()), "nan_bound": int(np.isnan(rsa[:, 0]).sum()),
               "bound_above_free": int(np.sum(rsa[:, 0] > rsa[:, 1] + 1e-6)), "buried_on_binding_gt_0.05": float(np.nanmean((rsa[:, 1] - rsa[:, 0]) > 0.05)),
               "manifest_sha256": digest(output(root, "pinder") / "manifest-v1.json"), "files": {f: digest(out / f) for f in files},
               "seconds": round(time.time() - began, 1), "test_data_included": False}
    if side_table: summary["free_unit"] = "side"
    atomic_json(out / "verification.json", summary); return summary


class ResidueTable:
    """Per-residue RSA, physical chains, optional interaction sides and cross-side contacts."""

    def __init__(self, root, table=TABLE):
        path = output(root, "pinder") / table; self.verification_sha256 = digest(path / "verification.json")
        self.index = {cid: i for i, cid in enumerate(read(path / "ids.json"))}; self.offsets = np.load(path / "offsets.npy")
        self.rsa = np.load(path / "rsa.npy", mmap_mode="r"); self.chain = np.load(path / "chain.npy", mmap_mode="r")
        self.side = None
        if (path / "side.npy").exists():
            verification = read(path / "verification.json")
            if verification.get("free_unit") != "side" or verification.get("files", {}).get("side.npy") != digest(path / "side.npy"):
                raise ValueError("side table must certify side-based free RSA")
            self.side = np.load(path / "side.npy", mmap_mode="r")
            if self.side.shape != self.chain.shape or self.side.dtype.kind not in "iu" or np.any(self.side < 0):
                raise ValueError("invalid per-residue side codes")
        self.pair_offsets = np.load(path / "pair_offsets.npy")
        self.i, self.j, self.d = (np.load(path / f"pair_{k}.npy", mmap_mode="r") for k in ("i", "j", "d"))

    def row(self, cid):
        k = self.index[cid]; a, b = self.offsets[k], self.offsets[k + 1]; p, q = self.pair_offsets[k], self.pair_offsets[k + 1]
        row = {"rsa": np.asarray(self.rsa[a:b], np.float32), "chain": np.asarray(self.chain[a:b], np.int64),
                "i": np.asarray(self.i[p:q], np.int64), "j": np.asarray(self.j[p:q], np.int64), "d": np.asarray(self.d[p:q], np.float32)}
        if self.side is not None: row["side"] = np.asarray(self.side[a:b], np.int64)
        return cross_contacts(row)


def interaction_sides(r):
    """Logical interaction side, retaining physical chain codes for legacy rows."""
    return r.get("side", r["chain"])


def cross_contacts(r):
    """Ignore same-side entries even if an input contact list includes H-L pairs."""
    if "side" not in r: return r
    side = interaction_sides(r); keep = side[r["i"]] != side[r["j"]]
    return {**r, **{k: r[k][keep] for k in ("i", "j", "d")}}


def surface_pairs(r):
    """Every cross-chain pair of surface residues (free RSA >= 0.1), a < b."""
    surf = np.flatnonzero(np.nan_to_num(r["rsa"][:, 1], nan=0.0) >= SURFACE_RSA); c = interaction_sides(r)[surf]; pa, pb = [], []
    codes = np.unique(c)
    for x in range(len(codes)):
        for y in range(x + 1, len(codes)):
            sa, sb = surf[c == codes[x]], surf[c == codes[y]]; pa.append(np.repeat(sa, len(sb))); pb.append(np.tile(sb, len(sa)))
    if not pa: return np.zeros(0, np.int64), np.zeros(0, np.int64)
    a, b = np.concatenate(pa), np.concatenate(pb); return np.minimum(a, b), np.maximum(a, b)


def pair_targets(r, a, b):
    """Soft targets for node pairs (0 where the pair is not a <= 10 A contact)."""
    r = cross_contacts(r)
    n = len(r["rsa"]); key = r["i"] * n + r["j"]; q = np.minimum(a, b) * n + np.maximum(a, b)
    if not len(key): return np.zeros(len(a), np.float32)
    pos = np.minimum(np.searchsorted(key, q), len(key) - 1); return np.where(key[pos] == q, soft(r["d"][pos]), 0.0).astype(np.float32)


def sample_pairs(r, rng, size=PAIRS):
    """(a, b, target, weight) for one training complex: half contacts between surface residues, half uniform surface pairs."""
    r = cross_contacts(r)
    out = (np.zeros(size, np.int32), np.zeros(size, np.int32), np.zeros(size, np.float32), np.zeros(size, np.float32))
    surf = np.nan_to_num(r["rsa"][:, 1], nan=0.0) >= SURFACE_RSA; s = np.flatnonzero(surf); c = interaction_sides(r)
    if len(np.unique(c[s])) < 2: return out
    both = surf[r["i"]] & surf[r["j"]]; ci, cj = r["i"][both], r["j"][both]; npos = size // 2 if len(ci) else 0
    k = rng.choice(len(ci), npos) if npos else np.zeros(0, np.int64); m = size - npos
    a = rng.choice(s, m); b = np.empty(m, np.int64)
    for ca in np.unique(c[a]):
        sel = c[a] == ca; b[sel] = rng.choice(s[c[s] != ca], int(sel.sum()))
    aa = np.concatenate((ci[k], a)); bb = np.concatenate((cj[k], b))
    return aa.astype(np.int32), bb.astype(np.int32), pair_targets(r, aa, bb), np.ones(size, np.float32)


def attach(graph, table, cid, n, sample, visits, decoy=False, within=False, mask=None, quartets=0, topk_cap=0):
    """Add rsa_residue (2, n: bound, free; NaN -> -1) and, for training sources, edge_a / edge_b / edge_target / edge_weight
    (2, P, both branches identical) to a PINDER paired graph. decoy (decoy-rank-v1): also the re-typed decoy fields
    decoy_idx / decoy_type / decoy_mask (2, DECOY_SLOTS) and decoy_valid (2,) from retype(), drawn from their own RNG
    stream [DECOY_SALT, crc32(id), visit], so the sampled pairs are unchanged. within (negatives-v1): also the
    within-complex listwise fields within_a (2, A), within_c / within_t / within_mask (2, A, C), within_valid (2, A) from
    within_sample(), own RNG stream [WITHIN_SALT, crc32(id), visit]. mask (hotspot-mask-v1): (store, oracle, keep, soft)
    adds mask_keep_idx (2, n) int32 / mask_keep_mask (2, n) float32 (the UNMASKED nodes, padded 0 / 0) and mask_stats (2, 3)
    float32 (kept, surface, fallback) from hotspot_keep(), own RNG stream [MASK_SALT, crc32(id), visit]. hotspot-mask-v2:
    mask = (store, oracle, keep, soft, sides, prob) with (sides, prob) != (both, 1) -> hotspot_fields2() + mask_side (2,) int32.
    quartets (quartet-rank-v1): count Q > 0 adds quartet_idx (2, Q, 4) int32 / quartet_mask (2, Q) float32 (quartet_fields on the
    free branch's node types and node_mask), visit stream [QUARTET_SALT, crc32(id), visit]; 0 (default) attaches nothing.
    topk_cap > 0 adds TOPK_FIELDS on its own visit stream, with padding masked; 0 attaches no spectral fields."""
    r = table.row(cid)
    if "side" in r:
        side = np.zeros(n, np.int32); side[:len(r["rsa"])] = r["side"]
        if "residue_side" in graph and not np.array_equal(graph["residue_side"][:, :len(r["rsa"])], np.stack((r["side"],) * 2)):
            raise ValueError("graph and residue-table sides disagree")
        graph["residue_side"] = np.stack((side, side))
    if len(r["rsa"]) > n: raise AssertionError((cid, "residue table larger than the padded graph"))
    rsa = np.full((2, n), -1.0, np.float32); rsa[:, :len(r["rsa"])] = np.nan_to_num(r["rsa"].T, nan=-1.0); graph["rsa_residue"] = rsa
    if sample:
        visits[cid] = visits.get(cid, 0) + 1
        a, b, t, w = sample_pairs(r, np.random.default_rng([SALT, zlib.crc32(cid.encode()), visits[cid]]))
        for name, value in (("edge_a", a), ("edge_b", b), ("edge_target", t), ("edge_weight", w)): graph[name] = np.stack((value, value))
        if decoy:
            values = retype(r, residue_types(graph["nodes"][0, :len(r["rsa"])]), np.random.default_rng([DECOY_SALT, zlib.crc32(cid.encode()), visits[cid]]))
            for name, value in zip(DECOY_FIELDS, values): graph[name] = np.stack((value, value))
        if within:  # True / "distance" (negatives-v1) or "drsa" (drsa-within-v1)
            values = within_sample(r, np.random.default_rng([WITHIN_SALT, zlib.crc32(cid.encode()), visits[cid]]),
                                   target="drsa" if within == "drsa" else "distance", stats=True)
            for name, value in zip(WITHIN_FIELDS, values): graph[name] = np.stack((value, value))
        if mask is not None:
            store, oracle, keep, soft, *extra = mask; sides, prob = extra if extra else ("both", 1.0)
            rng = np.random.default_rng([MASK_SALT, zlib.crc32(cid.encode()), visits[cid]])
            if sides == "both" and prob == 1.0:  # hotspot-mask-v1 path, unchanged
                values = hotspot_fields(r, cid, n, store, oracle, keep, soft, rng); names = MASK_FIELDS
            else:  # hotspot-mask-v2: augmentation draw on its own stream [MASK2_SALT, crc32(id), visit]
                values = hotspot_fields2(r, cid, n, store, oracle, keep, soft, rng, sides, prob,
                                         np.random.default_rng([MASK2_SALT, zlib.crc32(cid.encode()), visits[cid]])); names = MASK2_FIELDS
            for name, value in zip(names, values): graph[name] = np.stack((value, value))
        if quartets:  # quartet-rank-v1: own streams, so every other sampled field is unchanged
            m = len(r["rsa"]); active = graph["node_mask"][1, :m] > 0 if "node_mask" in graph else np.ones(m, bool)
            idx, qm = quartet_fields(r, cid, graph["nodes"][1, :m], active, int(quartets),
                                     np.random.default_rng([QUARTET_SALT, zlib.crc32(cid.encode()), visits[cid]]))
            graph["quartet_idx"] = np.stack((idx, idx)); graph["quartet_mask"] = np.stack((qm, qm))
        if topk_cap:
            active = graph["node_mask"][1, :len(r["rsa"])] > 0
            fields = topk_grid(r, active, int(topk_cap), np.random.default_rng([TOPK_SALT, zlib.crc32(cid.encode()), visits[cid]]))
            for name, value in zip(TOPK_FIELDS, fields): graph[name] = np.stack((value, value))
    return graph


# Target-only spectral matching. Independent sampling stream; no fields or work
# at weight zero. Interaction sides, rather than physical chains, define the grid.
TOPK_SALT = 45989
TOPK_FIELDS = ("topk_a", "topk_b", "topk_mask", "topk_crystal")
TOPK_SLOT = 24  # after residue quartet 10:13, chain quartet 13:23 and quartet distill 23 (production_train.DISTILL_SLOT)


def topk_grid(r, active, cap, rng):
    """Capped cross-side surface grid and the existing within dRSA target.

    Include active dRSA-positive residues first (even below the surface RSA
    threshold), sampling these if over cap, then fill from other surface rows.
    Padded indices are zero with a false pair mask. H+L share a side.
    """
    if cap < 1: raise ValueError("edge top-k cap must be positive")
    side = interaction_sides(r); surface = (np.nan_to_num(r["rsa"][:, 1], nan=0.) >= SURFACE_RSA) & np.asarray(active, bool)
    codes = np.unique(side[np.asarray(active, bool)])
    a = np.zeros(cap, np.int32); b = a.copy(); mask = np.zeros((cap, cap), bool)
    if len(codes) != 2: return a, b, mask, np.zeros((cap, cap), np.float32)
    drsa = np.clip(np.nan_to_num(r["rsa"][:, 1] - r["rsa"][:, 0], nan=0.), 0., 1.)
    chosen = []
    for code in codes:
        positive = np.flatnonzero((drsa > 0) & np.asarray(active, bool) & (side == code))
        if len(positive) > cap:
            idx = rng.choice(positive, cap, replace=False)
        else:
            rest = np.flatnonzero(surface & (side == code) & (drsa <= 0))
            fill = min(cap - len(positive), len(rest))
            extra = rng.choice(rest, fill, replace=False) if len(rest) > fill else rest
            idx = np.concatenate((positive, extra))
        chosen.append(np.sort(idx))
    na, nb = map(len, chosen); a[:na] = chosen[0]; b[:nb] = chosen[1]; mask[:na, :nb] = True
    target = pair_targets(r, np.repeat(a, cap), np.tile(b, cap)).reshape(cap, cap)
    target = target * np.minimum(drsa[a, None], drsa[b][None, :])
    return a, b, mask, np.where(mask, target, 0.).astype(np.float32)


def topk_double_centre(prediction, target, mask):
    """Remove additive row/column terms on valid entries; empty rows stay zero.

    Production grids are Cartesian rectangles, where ordinary double centring
    is exact. For masks with holes use the masked additive least-squares
    projection: a single row/column-mean subtraction is not invariant there.
    The batch-level conditional avoids running that fallback on padded grids.
    """
    import jax
    import jax.numpy as jnp
    dtype = jnp.result_type(prediction, target, jnp.float32)
    prediction = jnp.asarray(prediction, dtype); target = jnp.asarray(target, dtype)
    m = mask.astype(bool); s = jnp.where(m, prediction, 0.); t = jnp.where(m, target, 0.)
    rows = jnp.sum(m, axis=-1); cols = jnp.sum(m, axis=-2)
    count = jnp.maximum(jnp.sum(m, axis=(-2, -1), keepdims=True), 1)
    rectangular = jnp.all(m == ((rows > 0)[..., :, None] & (cols > 0)[..., None, :]))

    def rectangle(_):
        def centre(x):
            r = jnp.sum(x, axis=-1, keepdims=True) / jnp.maximum(rows[..., :, None], 1)
            c = jnp.sum(x, axis=-2, keepdims=True) / jnp.maximum(cols[..., None, :], 1)
            return jnp.where(m, x - r - c + jnp.sum(x, axis=(-2, -1), keepdims=True) / count, 0.)
        return centre(s), centre(t)

    def holes(_):
        na, nb = m.shape[-2:]; dtype = s.dtype
        diag_a = jnp.eye(na, dtype=dtype) * rows[..., :, None]
        diag_b = jnp.eye(nb, dtype=dtype) * cols[..., :, None]
        normal = jnp.concatenate((jnp.concatenate((diag_a, m.astype(dtype)), axis=-1),
                                  jnp.concatenate((jnp.swapaxes(m, -2, -1).astype(dtype), diag_b), axis=-1)), axis=-2)
        inverse = jax.lax.stop_gradient(jnp.linalg.pinv(normal, rtol=1e-6, hermitian=True))
        x = jnp.stack((s, t), axis=-1)
        rhs = jnp.concatenate((jnp.sum(x, axis=-2), jnp.sum(x, axis=-3)), axis=-2)
        coefficients = inverse @ rhs
        centred = jnp.where(m[..., None], x - coefficients[..., :na, None, :] - coefficients[..., None, na:, :], 0.)
        return centred[..., 0], centred[..., 1]

    return jax.lax.cond(rectangular, rectangle, holes, operand=None)


def topk_energy_loss(prediction, target, mask, valid, k=4, centre="global"):
    """Target-only top-k singular subspace energy, averaged over usable complexes.

    Global centring retains the historical mask mean, energy floor and numerical
    null-vector handling. Double centring removes additive row/column terms and
    skips zero targets or rank < k. Its scale-invariant quotient extends to loss
    1 at zero prediction energy. Signed centring instead matches D(S) to the
    rank-k reconstruction D_k(T), with a signed inner product normalised by
    ||G(S)|| ||D_k(T)||; it penalises marginal energy relative to positively
    aligned interactions. The centred target and its SVD are detached.
    Returns (loss, fraction of valid complexes covered).
    """
    import jax
    import jax.numpy as jnp
    if k < 1: raise ValueError("edge top-k k must be positive")
    if centre not in ("global", "double", "signed"): raise ValueError(centre)
    target = jax.lax.stop_gradient(target)
    if centre in ("double", "signed"):
        mask = mask.astype(bool)
        finite = jnp.all(jnp.isfinite(target) | ~mask.astype(bool), axis=(-2, -1))
        target = jnp.where(finite[:, None, None], target, 0.)
        if centre == "signed":
            count = jnp.maximum(jnp.sum(mask, axis=(-2, -1), keepdims=True), 1)
            masked = jnp.where(mask, prediction, 0.)
            global_prediction = jnp.where(mask, masked - jnp.sum(masked, axis=(-2, -1), keepdims=True) / count, 0.)
        prediction, target = topk_double_centre(prediction, target, mask)
        # The masked least-squares branch jointly solves two right-hand sides.
        # Detach here as well, so degenerate target SVDs never enter the AD graph.
        target = jax.lax.stop_gradient(target)
        def double_one(s, t, m, ok, g=None):
            count = jnp.sum(m); u, sigma, vh = jnp.linalg.svd(t, full_matrices=False)
            threshold = jnp.maximum(sigma[0] * 1e-6, 1e-8)
            rank = jnp.sum(sigma > threshold); kk = min(int(k), t.shape[0], t.shape[1])
            if centre == "signed":
                truncated = (u[:, :kk] * sigma[:kk]) @ vh[:kk]
                energy = jnp.sum(jnp.square(g)); target_energy = jnp.sum(jnp.square(sigma[:kk]))
                denominator = jnp.sqrt(jnp.where(energy > 0, energy, 1.)) * jnp.sqrt(jnp.where(target_energy > 0, target_energy, 1.))
                cosine = jnp.where(energy > 0, jnp.sum(s * truncated) / denominator, 0.)
                loss = 1. - jnp.clip(cosine, -1., 1.)  # bound roundoff at exact alignment
            else:
                projection = u[:, :kk].T @ s @ vh[:kk].T
                energy = jnp.sum(jnp.square(s))
                loss = 1. - jnp.sum(jnp.square(projection)) / jnp.where(energy > 0, energy, 1.)
            usable = ok.astype(bool) & (count > 1) & (jnp.sum(jnp.square(t)) > 1e-12 * jnp.maximum(count, 1)) & (rank >= k)
            return jnp.where(usable, loss, 0.), usable
        if centre == "signed":
            loss, usable = jax.vmap(double_one)(prediction, target, mask, valid.astype(bool) & finite, global_prediction)
        else:
            loss, usable = jax.vmap(double_one)(prediction, target, mask, valid.astype(bool) & finite)
        return jnp.sum(loss) / jnp.maximum(jnp.sum(usable), 1), jnp.sum(usable) / jnp.maximum(jnp.sum(valid), 1)
    # Keep the historical global path, including its energy floor and null-vector
    # handling, exactly as it was before the double-centring option.
    def one(s, t, m, ok):
        m = m.astype(bool); count = jnp.sum(m); denom = jnp.maximum(count, 1)
        s = jnp.where(m, s, 0.); t = jnp.where(m, t, 0.)
        mean_s = jnp.sum(s) / denom; s = jnp.where(m, s - mean_s, 0.)
        mean_t = jnp.sum(t) / denom
        t = jnp.where(m, t - mean_t, 0.)
        variance_t = jnp.sum(jnp.square(t))
        u, sigma, vh = jnp.linalg.svd(t, full_matrices=False)
        kk = min(int(k), t.shape[0], t.shape[1]); keep = sigma[:kk] > jnp.maximum(sigma[0] * 1e-6, 1e-8)
        projection = (u[:, :kk].T @ s @ vh[:kk].T) * (keep[:, None] & keep[None, :])
        energy = jnp.sum(jnp.square(s)); captured = jnp.sum(jnp.square(projection))
        loss = 1. - captured / jnp.maximum(energy, 1e-8 * denom)
        usable = ok.astype(bool) & (count > 1) & (variance_t > 1e-12 * denom) & jnp.any(keep)
        return jnp.where(usable, loss, 0.), usable
    loss, usable = jax.vmap(one)(prediction, target, mask, valid)
    return jnp.sum(loss) / jnp.maximum(jnp.sum(usable), 1), jnp.sum(usable) / jnp.maximum(jnp.sum(valid), 1)


def topk_terms(p, free, bound, a, b, mask, crystal, valid, target="crystal", k=4, centre="global"):
    """Unmasked free logits vs crystal dRSA target or detached bound logits."""
    import jax
    import jax.numpy as jnp
    def grids(z):
        cap = a.shape[-1]
        return jax.vmap(lambda zz, aa, bb: pair_logits(p, zz, jnp.repeat(aa, cap), jnp.tile(bb, cap)).reshape(cap, cap))(z, a, b)
    if target not in ("crystal", "bound"): raise ValueError(target)
    t = crystal if target == "crystal" else grids(bound)
    return topk_energy_loss(grids(free), t, mask, valid, k, centre)


def topk_provenance(weight, target, k, cap, centre="global"):
    if not weight: return {}
    return {"edge_topk": dict(weight=float(weight), target=target, k=int(k), cap=int(cap), centre=centre, salt=TOPK_SALT,
        embeddings="unmasked free branch, full encoder gradient; independent of hotspot masking",
        grid="active dRSA>0 residues first (subsample if over cap), then other RSA_free>=0.1 residues; own per-visit RNG; H+L together",
        target_definition="soft(d)*min(dRSA) from within target" if target == "crystal" else "stop_gradient(bound pair logits)",
        loss=("1 - ||U_centre(T)^T centre(S_free) V_centre(T)||_F^2 / max(||centre(S_free)||_F^2, 1e-8 * real_pairs); target-only SVD, numerical null vectors excluded" if centre == "global" else
              "1 - ||U_D(T)^T D(S_free) V_D(T)||_F^2 / ||D(S_free)||_F^2; target-only SVD, rank >= k required; zero prediction energy extends to loss 1" if centre == "double" else
              "1 - <D(S_free), D_k(T)> / (||G(S_free)||_F * ||D_k(T)||_F); centre=signed; detached rank-k double-centred target; zero global prediction energy extends to loss 1; cosine clipped to [-1,1] for roundoff"),
        skips=("empty or constant target; masked padding and invalid batch lanes; mean over usable complexes" if centre == "global" else
               "numerically zero double-centred target or rank < k; masked padding and invalid batch lanes; mean over usable complexes" if centre == "double" else
               "centre=signed: numerically zero double-centred target or rank < k; nonfinite targets, masked padding and invalid batch lanes; mean over usable complexes"),
        centring=("masked global mean (historical path)" if centre == "global" else
                  "masked row and column means plus grand mean on rectangular grids; additive least-squares projection for masks with holes; zero prediction has finite loss 1"),
        history=["pinder_edge_topk_loss", "pinder_edge_topk_covered"])}


# ---------------------------------------------------------------- decoy partners (decoy-rank-v1, 2026-10-29)
# Teach the edge head to reject decoy partners, not only to recognise interface-like surfaces (default off).
# A. re-typed decoys (--decoy-retype-weight): per training complex and visit, one chain at random; its interface residues
#    (heavy-atom distance <= 6 A to the other chain in the bound complex, residue-rsa-v1 pairs) except G / P / C; ceil(50%)
#    of them re-typed (at least 3, else the complex is skipped for this loss): D/E -> K/R, K/R -> D/E, any other residue ->
#    a type drawn from INTERFACE_COMPOSITION outside its chemistry class (never to G / P / C, so the G/P/C count is kept).
#    Same backbone, different chemistry, interface-like composition. The model runs a third pass (free-branch edges, nodes
#    re-typed) and scores the same sampled pairs; loss over the contact pairs (soft target > 0.5):
#    softplus(DECOY_MARGIN - (logit_true - logit_decoy)), per complex, then over complexes.
# B. in-batch cross-complex decoys (--decoy-batch-weight): no extra pass; for complex i and partner j = i + s (mod B),
#    s = 1..DECOY_PARTNERS, each contact pair (a_i, b_i) is paired with a residue b'_j from complex j's own contact pairs
#    (the free-branch embeddings: chain-isolated, so z_j[b'] carries only j's partner chain); same margin loss.
#    Batches may hold homologous complexes (cluster ids are not in the batch), a known source of false decoys.
DECOY_SALT = 8191
DECOY_SLOTS = 32
DECOY_INTERFACE_A = 6.0
DECOY_FRACTION = 0.5
DECOY_MIN = 3
DECOY_MARGIN = 1.0
DECOY_PARTNERS = 4
DECOY_FIELDS = ("decoy_idx", "decoy_type", "decoy_mask", "decoy_valid")
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"  # node one-hot order (jaxpropka.parameters.ALPHABET)
CHEMISTRY = {**dict.fromkeys("AVLIM", "hydrophobic"), **dict.fromkeys("FWY", "aromatic"), **dict.fromkeys("STNQ", "polar"),
             **dict.fromkeys("KR", "positive"), **dict.fromkeys("DE", "negative"), "H": "his", "G": "gly", "P": "pro", "C": "cys"}
NEVER_RETYPED = "GPC"
# Approximate amino-acid composition (%) of protein-protein interface residues, hand-set from published interface
# composition surveys (e.g. Jones & Thornton 1996 PNAS 93:13; Levy 2010 JMB 403:660; interfaces enriched in L, R, Y, W, M,
# depleted in K, D, E relative to the surface); not fitted to PINDER. Only relative values inside the allowed classes matter.
INTERFACE_COMPOSITION = {"A": 5.5, "C": 1.0, "D": 5.0, "E": 6.0, "F": 4.5, "G": 6.0, "H": 2.5, "I": 5.5, "K": 6.0, "L": 8.5,
                         "M": 2.5, "N": 4.5, "P": 4.5, "Q": 4.0, "R": 7.0, "S": 6.0, "T": 5.5, "V": 6.0, "W": 2.0, "Y": 6.0}


def _transition():
    """(21, 20) probabilities of the new type given the original (row 20: no / unknown type, never re-typed)."""
    out = np.zeros((21, 20)); freq = np.array([INTERFACE_COMPOSITION[x] for x in ALPHABET])
    for i, x in enumerate(ALPHABET):
        if x in NEVER_RETYPED: continue
        cls = CHEMISTRY[x]
        allowed = np.array([CHEMISTRY[y] == ("positive" if cls == "negative" else "negative") if cls in ("positive", "negative")
                            else CHEMISTRY[y] != cls and y not in NEVER_RETYPED for y in ALPHABET])
        out[i] = freq * allowed / (freq * allowed).sum()
    return out


TRANSITION = _transition()
RETYPABLE = TRANSITION.sum(axis=1) > 0  # (21,): index -1 (unknown) is row 20, False


def residue_types(onehot):
    """Type index per node from the 20 one-hot node columns, -1 where none is set."""
    onehot = np.asarray(onehot)[:, :20]; return np.where(onehot.max(axis=1) > 0.5, onehot.argmax(axis=1), -1).astype(np.int64)


def retype(r, aa, rng, slots=DECOY_SLOTS):
    """Re-typed decoy for one complex: (idx (slots,) int32 padded -1, new type (slots,) int32, mask (slots,) float32,
    valid () float32). r: ResidueTable row; aa: residue_types of its nodes."""
    idx = np.full(slots, -1, np.int32); new = np.zeros(slots, np.int32); mask = np.zeros(slots, np.float32); skip = (idx, new, mask, np.float32(0))
    r = cross_contacts(r); side = interaction_sides(r); codes = np.unique(side)
    if len(codes) < 2 or not len(r["d"]): return skip
    chosen = codes[rng.integers(len(codes))]; close = r["d"] <= DECOY_INTERFACE_A
    ends = np.concatenate((r["i"][close], r["j"][close])); interface = np.unique(ends[side[ends] == chosen])
    candidates = interface[RETYPABLE[aa[interface]]]; k = min(int(np.ceil(DECOY_FRACTION * len(candidates))), slots)
    if k < DECOY_MIN: return skip
    pick = np.sort(rng.choice(candidates, k, replace=False))
    idx[:k] = pick; new[:k] = [rng.choice(20, p=TRANSITION[aa[i]]) for i in pick]; mask[:k] = 1.0
    return idx, new, mask, np.float32(1)


# ---------------------------------------------------------------- model
def initialize_edges(params, seed):
    import jax
    import jax.numpy as jnp
    width = params["head"]["w"].shape[0]; kh, ko = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), SALT))
    dense = lambda k, a, b: {"w": jax.random.normal(k, (a, b), jnp.float32) / jnp.sqrt(float(a)), "b": jnp.zeros(b, jnp.float32)}
    return {**params, "aux_redge": {"norm": jnp.stack((jnp.ones(width), jnp.zeros(width))), "hidden": dense(kh, 2 * width, width), "out": dense(ko, width, 1)}}


def residue_embedding(p, tokens, n):
    from pkanet.model import norm
    return norm(p["aux_redge"]["norm"], tokens[:n])


def pair_logits(p, z, a, b):
    import jax
    import jax.numpy as jnp
    from pkanet.model import linear
    za, zb = z[a], z[b]; e = p["aux_redge"]
    return linear(e["out"], jax.nn.gelu(linear(e["hidden"], jnp.concatenate((za * zb, jnp.abs(za - zb)), axis=-1))))[..., 0]


def pair_logits_from(p, za, zb):
    """pair_logits on explicit embedding rows (..., W) (decoy pairs across complexes)."""
    import jax
    import jax.numpy as jnp
    from pkanet.model import linear
    e = p["aux_redge"]
    return linear(e["out"], jax.nn.gelu(linear(e["hidden"], jnp.concatenate((za * zb, jnp.abs(za - zb)), axis=-1))))[..., 0]


def retype_nodes(nodes, idx, new, mask):
    """One graph's nodes (n, F) with the 20 type columns of rows idx[mask > 0] set to one_hot(new); padding is dropped."""
    import jax
    import jax.numpy as jnp
    safe = jnp.where(mask > 0, idx, nodes.shape[0])
    return nodes.at[safe, :20].set(jax.nn.one_hot(new, 20, dtype=nodes.dtype), mode="drop")


def contact_weight(target, weight, valid):
    """(B, P) float mask of the margin pairs: sampled contacts with soft target > 0.5 of valid complexes."""
    import jax.numpy as jnp
    return ((target > 0.5) & (weight > 0) & valid[:, None]).astype(jnp.float32)


def margin_loss(true, decoy, weight, margin=DECOY_MARGIN):
    """softplus(margin - (true - decoy)) averaged per complex over weight > 0 (leading axis = complex; true broadcasts
    against decoy), then over complexes with at least one weighted pair."""
    import jax
    import jax.numpy as jnp
    per = jax.nn.softplus(margin - (true - decoy)); w = jnp.broadcast_to(weight, per.shape)
    b = per.shape[0]; per = per.reshape(b, -1); w = w.reshape(b, -1); n = jnp.sum(w, axis=1); counted = n > 0
    return jnp.sum(jnp.where(counted, jnp.sum(per * w, axis=1) / jnp.maximum(n, 1e-6), 0.0)) / jnp.maximum(jnp.sum(counted), 1)


def batch_decoy_index(b, contact, valid, partners=DECOY_PARTNERS):
    """In-batch decoys: (j (B, K) partner complex, b' (B, K, P) node of j, mask (B, K, P)). Partner j = (i + s) mod B,
    s = 1..K; slot p of complex i takes j's contact slot order_j[p mod count_j] (contacts first), so b' is a residue of j's
    own interface patch. Masked: i's slot not a contact, j padding / without contacts, j == i (batch <= K)."""
    import jax.numpy as jnp
    batch, pairs = b.shape; contact = contact > 0
    count = jnp.sum(contact, axis=1); order = jnp.argsort(1 - contact.astype(jnp.int32), axis=1)  # stable: contacts first
    i = jnp.arange(batch); j = (i[:, None] + jnp.arange(1, partners + 1)[None, :]) % batch
    slot = jnp.arange(pairs)[None, None, :] % jnp.maximum(count[j], 1)[..., None]
    q = jnp.take_along_axis(order[j], slot, axis=-1); bprime = jnp.take_along_axis(b[j], q, axis=-1)
    mask = contact[:, None, :] & ((count[j] > 0) & valid[j] & (j != i[:, None]))[..., None]
    return j, bprime, mask.astype(jnp.float32)


def decoy_provenance(retype_weight, batch_weight):
    out = {}
    if retype_weight: out["decoy_retype"] = {"weight": float(retype_weight), "margin": DECOY_MARGIN, "slots": DECOY_SLOTS, "interface_A": DECOY_INTERFACE_A,
        "fraction": DECOY_FRACTION, "minimum": DECOY_MIN, "never_retyped": NEVER_RETYPED, "composition": INTERFACE_COMPOSITION,
        "definition": "third pass on the free branch with one chain's interface residues re-typed (D/E <-> K/R, others to an interface-composition type "
                      "outside their chemistry class); softplus(margin - (logit_true - logit_decoy)) over sampled contacts with target > 0.5 (production_residue)"}
    if batch_weight: out["decoy_batch"] = {"weight": float(batch_weight), "margin": DECOY_MARGIN, "partners": DECOY_PARTNERS,
        "definition": "free-branch embeddings: contact pair (a_i, b_i) vs (a_i, b'_j), b'_j from complex j = i + 1..K (mod batch)'s own contact pairs; "
                      "softplus(margin - (logit_true - logit_decoy)); homologous complexes may share a batch (production_residue)"}
    return out


# ---------------------------------------------------------------- negatives-v1 (2026-10-29)
# The in-batch decoys of decoy-rank-v1 (--decoy-batch-weight) became a contrastive loss that aligned chain embeddings by
# protein family (homodimer swaps 0.95, Ab/Ag vs Ab/Ag decoys at chance). Negatives here share family / class with the
# positive, so only the pairing differs (default off):
# A. within-complex listwise (--within-weight): per training complex and visit, up to WITHIN_ANCHORS anchors drawn from
#    the interface residues of both chains (interface = free RSA >= 0.1 and at least one cross-chain partner <= 10 A in
#    residue-rsa-v1's pairs); per anchor up to WITHIN_CANDIDATES candidates, all interface residues of the other chain(s):
#    every contact of the anchor (pair <= 10 A whose partner is an interface residue; target soft(d)) when they fit, the
#    rest filled with that chain's other interface residues (target 0, > 10 A from the anchor), random subsample when there
#    are more. When the contacts alone exceed the slots, WITHIN_RESERVE slots stay for non-contacts (contacts subsampled).
#    Anchors without a contact or without a non-contact are not used. Loss on the free branch: softmax over the candidates
#    of pair_logits_from(z[a], z[c]), cross-entropy against target / sum(target), mean over valid anchors per complex,
#    then over complexes.
# B. same-class swaps (--swap-weight, --swap-mode): in-batch partners j of complex i must share i's stratum (pool-v4
#    pinder.tsv / pinder-val.tsv: hetero 0, homo 1, Ab/Ag 2), j != i, never homo (homodimers are neither anchors nor
#    decoys); the first SWAP_PARTNERS such j in cyclic batch order i+1, i+2, ...; fewer (masked) when the batch has fewer.
#    Each contact pair (a_i, b_i) vs (a_i, b'_j), margin loss as decoy-rank-v1. class: b'_j = j's contact slot p mod
#    count_j (as batch_decoy_index); curv: b'_j = the residue among j's contact slots whose curvature proxy is nearest to
#    that of b_i (first slot on ties).
# Curvature proxy (curvature()): per residue, free-branch (intra-chain) neighbours of the 20 A residue graph, self
#    excluded: c_i = || sum_j w_ij d_ij || / sum_j w_ij, d_ij = edge[..., 16:19] (unit CA_i -> CA_j direction in i's
#    backbone frame), w_ij = sum of the first CURV_RBF_BINS RBF columns edge[..., :8] = sum_{b<8} exp(-((d - 4b/3)/1.5)^2)
#    (centres 0 - 9.33 A of linspace(0, 20, 16)): 1.99 for 2-8 A, 1.68 at 9 A, 1.00 at 10 A, 0.31 at 11 A, 0.04 at 12 A
#    (1.50 at 0 A), i.e. a soft 10 A sphere, flat inside, non-increasing beyond 4 A. c ~ 0 when neighbours surround the residue, -> 1 when they all sit on one side (convex tip).
#    Residues with an invalid backbone frame (direction columns zeroed by the graph builder) get c = 0.
WITHIN_SALT = 12289
WITHIN_ANCHORS = 64
WITHIN_CANDIDATES = 32
WITHIN_RESERVE = 8
WITHIN_FIELDS = ("within_a", "within_c", "within_t", "within_mask", "within_valid")
# drsa-within-v1 (2026-11-01): --within-target {distance,drsa}. drsa: contact candidate c of anchor a gets
# soft(d_ac) * min(dRSA_a, dRSA_c), dRSA = clip(RSA_free - RSA_bound, 0, 1) (residue-rsa-v1 rsa[:, 1] free, rsa[:, 0] bound,
# NaN -> 0); non-contacts 0; anchors whose summed target is < WITHIN_DRSA_MIN are dropped (row zeroed like padding, valid 0).
# Anchor eligibility and candidate sampling stay distance-defined (identical RNG draws), so only t and valid change.
WITHIN_TARGETS = ("distance", "drsa")
WITHIN_DRSA_MIN = 1e-6
# cumulative per-process counters of within_sample(stats=True) calls (threaded loader: guarded by the lock); history loader_counts.within
WITHIN_STATS = {"complexes": 0, "anchors": 0, "dropped_drsa": 0}
WITHIN_LOCK = threading.Lock()
SWAP_PARTNERS = 4
STRATA = {"hetero": 0, "homo": 1, "Ab/Ag": 2}
HOMO = STRATA["homo"]
CURV_RBF_BINS = 8


def interface_mask(r):
    """(nodes,) bool: surface (free RSA >= 0.1) residues with at least one cross-chain partner <= 10 A."""
    r = cross_contacts(r)
    has = np.zeros(len(r["rsa"]), bool); has[r["i"]] = True; has[r["j"]] = True
    return has & (np.nan_to_num(r["rsa"][:, 1], nan=0.0) >= SURFACE_RSA)


def drsa(r):
    """(nodes,) float32 burial on binding dRSA = clip(RSA_free - RSA_bound, 0, 1), NaN -> 0 (residue-rsa-v1: rsa[:, 0] bound, rsa[:, 1] free)."""
    rsa = np.asarray(r["rsa"], np.float32)
    return np.clip(np.nan_to_num(rsa[:, 1] - rsa[:, 0], nan=0.0), 0.0, 1.0).astype(np.float32)


def within_sample(r, rng, anchors=WITHIN_ANCHORS, candidates=WITHIN_CANDIDATES, reserve=WITHIN_RESERVE, target="distance", stats=False):
    """Within-complex listwise sample for one complex: (a (A,) int32, c (A, C) int32, t (A, C) float32 soft targets,
    mask (A, C) float32, valid (A,) float32), padding 0. target "drsa" (drsa-within-v1): contact targets x min(dRSA_a, dRSA_c),
    anchors with summed target < WITHIN_DRSA_MIN zeroed (valid 0); same draws as "distance". stats: add to WITHIN_STATS."""
    if target not in WITHIN_TARGETS: raise ValueError(target)
    out = _within_distance(r, rng, anchors, candidates, reserve)
    dropped = 0
    if target == "drsa":
        a, c, t, mask, valid = out; dr = drsa(r)
        for s in np.flatnonzero(valid > 0):
            t[s] = t[s] * np.minimum(dr[a[s]], dr[c[s]]) * (t[s] > 0)
            if float(t[s].sum()) < WITHIN_DRSA_MIN: a[s] = 0; c[s] = 0; t[s] = 0.0; mask[s] = 0.0; valid[s] = 0.0; dropped += 1
    if stats:
        with WITHIN_LOCK:
            WITHIN_STATS["complexes"] += 1; WITHIN_STATS["anchors"] += int((out[4] > 0).sum()) + dropped; WITHIN_STATS["dropped_drsa"] += dropped
    return out


def _within_distance(r, rng, anchors, candidates, reserve):
    """negatives-v1 within_sample (distance targets), unchanged."""
    r = cross_contacts(r)
    a = np.zeros(anchors, np.int32); c = np.zeros((anchors, candidates), np.int32); t = np.zeros((anchors, candidates), np.float32)
    mask = np.zeros((anchors, candidates), np.float32); valid = np.zeros(anchors, np.float32); out = (a, c, t, mask, valid)
    iface = interface_mask(r); idx = np.flatnonzero(iface); chain = interaction_sides(r)
    if len(np.unique(chain[idx])) < 2: return out
    keep = iface[r["i"]] & iface[r["j"]]; pi, pj, pd = r["i"][keep], r["j"][keep], r["d"][keep]
    sets = {}
    for x in idx:  # contacts and non-contacts of every interface residue
        pos = np.concatenate((pj[pi == x], pi[pj == x])); dist = np.concatenate((pd[pi == x], pd[pj == x]))
        other = idx[chain[idx] != chain[x]]; neg = other[~np.isin(other, pos)]
        if len(pos) and len(neg): sets[int(x)] = (pos, dist, neg)
    usable = np.array(sorted(sets), np.int64)
    if not len(usable): return out
    pick = usable if len(usable) <= anchors else np.sort(rng.choice(usable, anchors, replace=False))
    for s, x in enumerate(pick):
        pos, dist, neg = sets[int(x)]; npos = min(len(pos), candidates - min(len(neg), reserve))
        if npos < len(pos): k = np.sort(rng.choice(len(pos), npos, replace=False)); pos, dist = pos[k], dist[k]
        nneg = min(len(neg), candidates - npos)
        if nneg < len(neg): neg = np.sort(rng.choice(neg, nneg, replace=False))
        m = npos + nneg; a[s] = x; c[s, :m] = np.concatenate((pos, neg)); t[s, :npos] = soft(dist); mask[s, :m] = 1.0; valid[s] = 1.0
    return out


def ranking_metrics(scores, gains):
    """Per-anchor ranking of `scores` against graded relevance `gains` (>= 0) over one candidate list (drsa-within-v1 scorer):
    NDCG over the full list (gain / log2(rank + 1), ties in scores broken by candidate order after a stable sort on -score)
    and Spearman (average ranks). None where undefined (all gains 0 for NDCG; constant gains or scores for Spearman)."""
    s = np.asarray(scores, np.float64); g = np.asarray(gains, np.float64)
    disc = 1.0 / np.log2(np.arange(2, len(g) + 2)); ideal = float(np.sum(np.sort(g)[::-1] * disc))
    ndcg = float(np.sum(g[np.argsort(-s, kind="stable")] * disc) / ideal) if ideal > 0 else None
    rho = None
    if np.ptp(g) > 0 and np.ptp(s) > 0:
        rs, rg = _avg_rank(s), _avg_rank(g); rs -= rs.mean(); rg -= rg.mean(); rho = float(np.sum(rs * rg) / np.sqrt(np.sum(rs * rs) * np.sum(rg * rg)))
    return ndcg, rho


def _avg_rank(x):
    order = np.argsort(x, kind="stable"); ranks = np.empty(len(x)); ranks[order] = np.arange(len(x), dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True); sums = np.bincount(inv, ranks)
    return sums[inv] / counts[inv]


def load_strata(root):
    """{PINDER id: stratum code} from pool-v4 pinder.tsv (training) and pinder-val.tsv (validation); unknown -> -1 at use."""
    import csv
    from .production_graphs import POOL_V4
    out = {}
    for name in ("pinder.tsv", "pinder-val.tsv"):
        with open(Path(root) / POOL_V4 / name) as handle:
            for row in csv.DictReader(handle, delimiter="\t"): out[row["id"]] = STRATA.get(row["stratum"], -1)
    return out


def strata_provenance(root):
    from .production_graphs import POOL_V4
    return {name: digest(Path(root) / POOL_V4 / name) for name in ("pinder.tsv", "pinder-val.tsv")}


def curvature(edge, edge_mask, neighbors, bins=CURV_RBF_BINS):
    """Curvature proxy (..., n) from residue-graph arrays edge (..., n, k, 20), edge_mask (..., n, k) (pass the free
    branch's intra-chain mask), neighbors (..., n, k); self excluded. See the block comment above."""
    import jax.numpy as jnp
    n = edge.shape[-3]; own = neighbors == jnp.arange(n)[:, None]
    w = jnp.sum(edge[..., :bins], axis=-1) * (edge_mask > 0) * ~own
    vec = jnp.sum(w[..., None] * edge[..., 16:19], axis=-2)
    return jnp.sqrt(jnp.sum(vec * vec, axis=-1)) / jnp.maximum(jnp.sum(w, axis=-1), 1e-6)


def within_loss(logits, target, mask, anchor_valid, valid):
    """Listwise cross-entropy: per anchor softmax over its masked candidates vs target / sum(target); mean over valid
    anchors per complex, then over complexes with at least one (leading axis = complex)."""
    import jax
    import jax.numpy as jnp
    m = mask > 0; logp = jax.nn.log_softmax(jnp.where(m, logits, -1e9), axis=-1)
    q = jnp.where(m, target, 0.0); q = q / jnp.maximum(jnp.sum(q, axis=-1, keepdims=True), 1e-9)
    ce = -jnp.sum(jnp.where(m, q * logp, 0.0), axis=-1)
    w = anchor_valid * valid[:, None]; n = jnp.sum(w, axis=1); counted = n > 0
    return jnp.sum(jnp.where(counted, jnp.sum(ce * w, axis=1) / jnp.maximum(n, 1e-6), 0.0)) / jnp.maximum(jnp.sum(counted), 1)


def swap_decoy_index(b, contact, valid, stratum, curv=None, partners=SWAP_PARTNERS):
    """Same-class in-batch decoys: (j (B, K), b' (B, K, P), mask (B, K, P)). j = the first K complexes in cyclic order
    i+1, i+2, ... with stratum[j] == stratum[i] != homo (and >= 0), j != i, j valid with contacts; b' from j's contact
    slots: slot p mod count_j (curv None, mode class) or the slot whose curv value is nearest to curv[i, b_i[p]]
    (curv (B, n), mode curv). Masked: i's slot not a contact, i invalid or homo, j missing."""
    import jax.numpy as jnp
    batch, pairs = b.shape; contact = contact > 0; count = jnp.sum(contact, axis=1)
    i = jnp.arange(batch); span = max(batch, partners + 1); shift = jnp.arange(1, span)
    jj = (i[:, None] + shift[None, :]) % batch
    ok = (jj != i[:, None]) & (stratum[jj] == stratum[:, None]) & (stratum[:, None] != HOMO) & (stratum[:, None] >= 0) \
        & valid[jj] & valid[:, None] & (count[jj] > 0)
    rank = jnp.argsort(jnp.where(ok, shift[None, :], span + shift[None, :]), axis=1)[:, :partners]
    j = jnp.take_along_axis(jj, rank, axis=1); jok = jnp.take_along_axis(ok, rank, axis=1)
    if curv is None:
        order = jnp.argsort(1 - contact.astype(jnp.int32), axis=1)  # stable: contacts first
        slot = jnp.arange(pairs)[None, None, :] % jnp.maximum(count[j], 1)[..., None]
        q = jnp.take_along_axis(order[j], slot, axis=-1)
    else:
        cb = jnp.take_along_axis(curv, b, axis=1)  # (B, P) curvature of each slot's b
        gap = jnp.abs(cb[:, None, :, None] - cb[j][:, :, None, :])  # (B, K, P_i, P_j)
        q = jnp.argmin(jnp.where(contact[j][:, :, None, :], gap, jnp.inf), axis=-1)
    bprime = jnp.take_along_axis(b[j], q, axis=-1)
    mask = contact[:, None, :] & jok[..., None]
    return j, bprime, mask.astype(jnp.float32)


def negatives_provenance(root, within_weight, swap_weight, swap_mode, within_target="distance"):
    out = {}
    if within_weight: out["within_listwise"] = {"weight": float(within_weight), "anchors": WITHIN_ANCHORS, "candidates": WITHIN_CANDIDATES, "reserve": WITHIN_RESERVE,
        "surface_rsa_min": SURFACE_RSA, "contact_A": CUTOFF_A,
        "definition": "free branch; anchors = interface residues (surface, a cross-chain partner <= 10 A) of both chains; candidates = interface residues of "
                      "the other chain, all contacts (soft target min(1, exp(-(d - 4) / 3))) + non-contacts (target 0); softmax cross-entropy vs normalised "
                      "target, mean over valid anchors per complex, then over complexes (production_residue.within_sample / within_loss)",
        **({"target": "drsa", "drsa_min": WITHIN_DRSA_MIN,
            "target_definition": "drsa-within-v1: contact target soft(d_ac) * min(dRSA_a, dRSA_c), dRSA = clip(RSA_free - RSA_bound, 0, 1) (residue-rsa-v1, "
                                 "NaN -> 0); non-contacts 0; anchors with summed target < 1e-6 dropped (valid 0; counted in history loader_counts.within); "
                                 "anchor eligibility and candidate sampling distance-defined, same draws as distance mode"} if within_target == "drsa" else {})}
    if swap_weight: out["swap_decoys"] = {"weight": float(swap_weight), "mode": swap_mode, "margin": DECOY_MARGIN, "partners": SWAP_PARTNERS, "strata": STRATA,
        "strata_sha256": strata_provenance(root),
        "curvature": {"rbf_bins": CURV_RBF_BINS, "definition": "c_i = ||sum_j w_ij d_ij|| / sum_j w_ij over free-branch neighbours (self excluded), d_ij unit "
                      "direction in i's frame, w_ij = sum of RBF bins 0-7 (centres 0-9.33 A)"} if swap_mode == "curv" else None,
        "definition": "free-branch embeddings: contact pair (a_i, b_i) vs (a_i, b'_j), j = first K same-stratum complexes in cyclic batch order (homo never "
                      "anchor or decoy), b'_j from j's contact slots (class: cyclic; curv: nearest curvature proxy); softplus(margin - (l_true - l_decoy)) "
                      "(production_residue.swap_decoy_index)"}
    return out


# ---------------------------------------------------------------- hotspot-mask-v1 (2026-10-30)
# Hotspot mask (default off; --mask-oracle {pesto,own,random}): the re-typed third pass of decoy-rank-v1 is replaced by a
# free-branch pass in which every residue OUTSIDE a small "hotspot" set has its residue-type one-hot zeroed (an all-zero
# one-hot, the existing unknown-type encoding; geometry, termini flags and frame validity are kept). Per training complex
# and visit (own RNG stream [MASK_SALT, crc32(id), visit]) the UNMASKED set is, per chain, the top round(keep x |S_c|)
# (at least 1) of that chain's surface residues S_c (free RSA >= 0.1, residue-rsa-v1) ranked by the oracle score: pesto =
# PeSTo protein-protein interface probability, own = the frozen within-0.3 model's free-branch edge-max score
# (OWN_FIELD); NaN ranks below every finite score, equal scores are ordered by a uniform draw from the visit's stream.
# random = a uniformly random round(keep x |S_c|) of S_c. soft > 0 additionally unmasks round(soft x |rest|) of the
# remaining SURFACE residues at random. Buried residues (free RSA < 0.1, or no RSA) are always masked: they carry no
# interface chemistry for a partner to read. A complex without a store record falls back to the random oracle for that
# visit (mask_stats[2] = 1, counted in the history). The edge BCE's free part, its free -> bound distillation and the
# within listwise loss read the masked pass's embeddings (production_train.AuxEngine); bound BCE, Siamese burial, gate and
# pKa keep the full sequence.
MASK_SALT = 16381
MASK_ORACLES = ("pesto", "own", "random")
ORACLE_FIELDS = {"pesto": "pesto", "own": "own_edgemax"}
OWN_FIELD = ORACLE_FIELDS["own"]
MASK_FIELDS = ("mask_keep_idx", "mask_keep_mask", "mask_stats")
HOTSPOT_STORE_FIELDS = ("pesto", "own_edgemax", "own_dburial", "rsa_free", "chain")


class HotspotStore:
    """Oracle side store by complex id (hotspot-mask-v1 FORMAT.md). store-v2 layout (records.bin, one zstd frame per record
    = every field's C-order bytes in metadata["fields"] order; index.npz ids / dims / offsets; metadata.json dtypes and
    symbolic shapes, default (n,)); record(cid) -> {field: (n,) array} or None when the complex has no record."""

    def __init__(self, path):
        import os
        self.path = Path(path); self.metadata = json.loads((self.path / "metadata.json").read_text())
        verification = self.path / "verification.json"
        if verification.exists() and not json.loads(verification.read_text()).get("passed", True): raise AssertionError((self.path, "verification failed"))
        self.verification_sha256 = digest(verification) if verification.exists() else None
        with np.load(self.path / "index.npz") as index:
            self.ids = index["ids"].astype(str); self.dims = np.asarray(index["dims"]).reshape(len(self.ids), -1); self.offsets = index["offsets"]
        names = self.metadata.get("dims"); cols = self.dims.shape[1]  # hotspot store: dims (N, 1) = [n]
        if not (isinstance(names, (list, tuple)) and len(names) == cols and all(isinstance(x, str) for x in names)): names = ["n", "k", "q", "s", "sk"][:cols]
        self.by_id = {cid: i for i, cid in enumerate(self.ids)}; self.names = list(names)
        self.fields = list(self.metadata["fields"]); self.dtypes = self.metadata["dtypes"]; self.shapes = self.metadata.get("shapes", {})
        missing = [f for f in ("pesto", OWN_FIELD) if f not in self.fields]
        if missing: raise AssertionError((self.path, "oracle fields missing", missing))
        self.fd = os.open(self.path / "records.bin", os.O_RDONLY)

    def __len__(self): return len(self.ids)

    def record(self, cid):
        import os
        import zstandard
        i = self.by_id.get(cid)
        if i is None: return None
        dims = dict(zip(self.names, (int(x) for x in self.dims[i])))
        blob = os.pread(self.fd, int(self.offsets[i + 1]) - int(self.offsets[i]), int(self.offsets[i]))
        raw = zstandard.ZstdDecompressor().decompress(blob); out = {}; position = 0
        for f in self.fields:
            dtype = np.dtype(self.dtypes[f]); sym = self.shapes.get(f, ["n"]) if isinstance(self.shapes, dict) else ["n"]
            shp = tuple(dims[d] if isinstance(d, str) else int(d) for d in sym)
            size = int(np.prod(shp)); out[f] = np.frombuffer(raw, dtype, count=size, offset=position).reshape(shp); position += size * dtype.itemsize
        if position != len(raw): raise ValueError((cid, "record length does not match its dims"))
        return out


class MemoryHotspotStore:
    """In-memory oracle store (tests, synthetic stand-in): {cid: {field: (n,) array}}."""

    def __init__(self, records): self.records = dict(records); self.verification_sha256 = "memory"; self.path = "memory"

    def __len__(self): return len(self.records)

    def record(self, cid): return self.records.get(cid)


def hotspot_keep(r, record, oracle, keep, soft, rng):
    """(unmasked (nodes,) bool, stats (kept, surface, fallback) float32) for one complex. r: ResidueTable row; record: the
    oracle store record (None -> random oracle, fallback 1, unless the oracle is random already). See the block comment."""
    if oracle not in MASK_ORACLES: raise ValueError(oracle)
    m = len(r["rsa"]); surface = np.nan_to_num(r["rsa"][:, 1], nan=0.0) >= SURFACE_RSA; chain = np.asarray(interaction_sides(r))
    fallback = oracle != "random" and record is None; mode = "random" if oracle == "random" or fallback else oracle
    score = None
    if mode != "random":
        score = np.asarray(record[ORACLE_FIELDS[mode]], np.float64)
        if score.shape != (m,): raise AssertionError(("oracle record does not match the residue table", score.shape, m))
    out = np.zeros(m, bool)
    for c in np.unique(chain):
        s = np.flatnonzero(surface & (chain == c))
        if not len(s) or keep <= 0: continue
        k = min(len(s), max(1, int(np.floor(keep * len(s) + 0.5))))
        if mode == "random": pick = rng.choice(s, k, replace=False)
        else:
            v = score[s]; v = np.where(np.isfinite(v), v, -np.inf); tie = rng.random(len(s))
            pick = s[np.lexsort((tie, -v))[:k]]  # descending score, NaN last, ties by the random draw
        out[pick] = True
    if soft > 0:
        rest = np.flatnonzero(surface & ~out); extra = min(len(rest), int(np.floor(soft * len(rest) + 0.5)))
        if extra: out[rng.choice(rest, extra, replace=False)] = True
    return out, np.array([out.sum(), surface.sum(), float(fallback)], np.float32)


def hotspot_fields(r, cid, n, store, oracle, keep, soft, rng):
    """(mask_keep_idx (n,) int32, mask_keep_mask (n,) float32, mask_stats (3,) float32): the unmasked nodes of one complex,
    padded to the graph size n (fixed per bucket)."""
    record = None if oracle == "random" or store is None else store.record(cid)
    kept, stats = hotspot_keep(r, record, oracle, keep, soft, rng); sel = np.flatnonzero(kept)
    idx = np.zeros(n, np.int32); mask = np.zeros(n, np.float32); idx[:len(sel)] = sel; mask[:len(sel)] = 1.0
    return idx, mask, stats


# ---------------------------------------------------------------- hotspot-mask-v2 (2026-10-30)
# Asymmetric augmentation (default off = v1: --mask-sides both --mask-prob 1). Per training complex and visit, from its own
# RNG stream [MASK2_SALT, crc32(id), visit] (two draws, always both: u ~ U(0, 1), side ~ {0, 1} uniform): with probability
# prob (u < prob) the visit is masked, otherwise mask_keep covers every residue (identity mask: the masked pass equals the
# free pass, so that visit's losses are the unmasked engine's). A masked visit with sides = one applies the v1 rule
# (hotspot_keep, the v1 stream [MASK_SALT, ...] unchanged) to chain code `side` only; every residue of the other chain
# (buried included) keeps its type. sides = both applies the v1 rule to both chains. mask_side (int32): -1 unmasked visit,
# 0 / 1 the masked chain, 2 both chains. mask_stats (kept, surface, fallback) count the MASKED chain(s) only (0, 0, 0 for
# an unmasked visit), so the history kept fraction stays ~keep. A visit that is not masked never reads the store.
MASK2_SALT = 32749
MASK_SIDES = ("both", "one")
MASK2_FIELDS = MASK_FIELDS + ("mask_side",)


def hotspot_choice(prob, sides, choice_rng):
    """mask_side for one visit: -1 (not masked), 0 / 1 (sides one), 2 (sides both). Always two draws from choice_rng."""
    if sides not in MASK_SIDES: raise ValueError(sides)
    u = float(choice_rng.random()); side = int(choice_rng.integers(2))
    if not u < prob: return -1
    return side if sides == "one" else 2


def hotspot_keep2(r, record, oracle, keep, soft, rng, side):
    """(unmasked (nodes,) bool, stats (kept, surface, fallback) of the masked chain(s)) for mask_side `side` (see above)."""
    m = len(r["rsa"])
    if side == -1: return np.ones(m, bool), np.zeros(3, np.float32)
    kept, stats = hotspot_keep(r, record, oracle, keep, soft, rng)
    if side == 2: return kept, stats
    chain = np.asarray(interaction_sides(r)); on = chain == side; surface = np.nan_to_num(r["rsa"][:, 1], nan=0.0) >= SURFACE_RSA
    out = kept | ~on
    return out, np.array([(kept & on & surface).sum(), (on & surface).sum(), stats[2]], np.float32)


def hotspot_fields2(r, cid, n, store, oracle, keep, soft, rng, sides, prob, choice_rng):
    """hotspot_fields + mask_side (int32 scalar): the v2 augmentation (block comment above)."""
    side = hotspot_choice(prob, sides, choice_rng)
    record = None if side == -1 or oracle == "random" or store is None else store.record(cid)
    kept, stats = hotspot_keep2(r, record, oracle, keep, soft, rng, side); sel = np.flatnonzero(kept)
    idx = np.zeros(n, np.int32); mask = np.zeros(n, np.float32); idx[:len(sel)] = sel; mask[:len(sel)] = 1.0
    return idx, mask, stats, np.int32(side)


def mask_nodes(nodes, idx, mask):
    """One graph's nodes (n, F) with the 20 type columns zeroed on every row NOT listed in idx[mask > 0] (jax)."""
    import jax.numpy as jnp
    safe = jnp.where(mask > 0, idx, nodes.shape[0]); keep = jnp.zeros(nodes.shape[0], bool).at[safe].set(True, mode="drop")
    return nodes.at[:, :20].set(jnp.where(keep[:, None], nodes[:, :20], jnp.zeros((), nodes.dtype)))


def mask_nodes_np(nodes, kept):
    """numpy mask_nodes for the scorers: kept (m,) bool over the first m rows; rows >= m (padding) untouched."""
    out = np.array(nodes, copy=True); m = len(kept); out[:m, :20] = np.where(np.asarray(kept)[:, None], out[:m, :20], 0); return out


def hotspot_provenance(oracle, keep, soft, store, sides="both", prob=1.0):
    if oracle is None: return {}
    return {"hotspot_mask": {"oracle": oracle, "keep": float(keep), "soft": float(soft), "buried_masked": True,
        "sides": sides, "prob": float(prob),
        **({"augmentation": "hotspot-mask-v2: per visit (own stream [MASK2_SALT, crc32(id), visit]) masked with probability prob, else identity mask "
                            "(every residue kept); sides one: the v1 rule on one chain drawn uniformly, the other chain fully unmasked; mask_side -1 / 0 / 1 / 2 "
                            "(history pinder_mask_visit_fraction, pinder_mask_side_fraction = chain-1 share of one-sided visits)", "salt2": MASK2_SALT}
           if (sides, float(prob)) != ("both", 1.0) else {}),
        "surface_rsa_min": SURFACE_RSA, "oracle_field": ORACLE_FIELDS.get(oracle), "salt": MASK_SALT,
        "store": None if store is None else str(store.path), "store_verification_sha256": None if store is None else store.verification_sha256,
        "store_records": None if store is None else len(store),
        "fallback": "complex without a store record -> random oracle for that visit (counted: history pinder_mask_fallbacks)",
        "definition": "third pass on the free branch with the residue-type one-hot zeroed on every residue outside the unmasked set: per chain the top "
                      "round(keep x surface) surface residues (free RSA >= 0.1) by the oracle (NaN lowest, ties by a random draw; random: uniform), plus "
                      "round(soft x rest) of the remaining surface residues at random; buried residues always masked (no interface chemistry). Edge BCE free "
                      "part + free -> bound distillation and the within listwise loss on the masked pass; bound BCE, Siamese burial, gate, pKa unchanged "
                      "(production_residue.hotspot_keep / mask_nodes; replaces the re-typed pass)"}}


# ---------------------------------------------------------------- quartet-rank-v1 (2026-11-15): native-pairing quartets
# --quartet-weight L (default 0 = off, no fields attached, objective unchanged): per training complex and visit
# QUARTET_COUNT quartets (i, j, k, l) from the crystal contact table of the visited complex (residue-rsa-v1 pairs, every
# cross-chain pair <= 10 A): native contacts i-j and k-l (both in the table, both endpoints surface: free RSA >= 0.1, active
# nodes), crossed pairs i-l and k-j ABSENT from the complete <= 10 A table, same oriented chain pair (chain[i] = chain[k] <
# chain[j] = chain[l]; contacts oriented by chain code, not residue index) and distinct endpoints (i != k, j != l).
# Loss = mean softplus(QUARTET_MARGIN - (s_ij + s_kl - s_il - s_kj)) per complex over its quartets, then over complexes with
# at least one (complexes without a valid quartet are masked for this term only); s = aux_redge logits on the UNMASKED
# free-branch residue embeddings (the residue-edge head; full gradient into the encoder). Any additive per-residue score
# s_ab = u_a + v_b cancels in the difference, so only partner-specific compatibility can lower it.
# Sampler = pairing-rank-v1 core.quartet_pool / sample: a deterministic pool per complex (stream [QUARTET_POOL_SALT,
# crc32(id)], rejection sampling, 8 attempts x 4096 draws, unique rows, capped at QUARTET_POOL per mode) of general
# quartets and chemically matched quartets (charge_class[i] = charge_class[k], charge_class[j] = charge_class[l], at least one
# charged endpoint class; contacts grouped by (chain_i, chain_j, class_i, class_j) so rare charged comparisons are found);
# per visit (stream [QUARTET_SALT, crc32(id), visit]) QUARTET_COUNT / 2 general + QUARTET_COUNT / 2 chemical rows with
# replacement (all general if no chemical pool, all chemical if no general pool). Charge class (deviation from
# pairing-rank-v1, which used the frozen model's predicted free pKa at pH 7): residue type D/E -1, K/R +1, everything else 0
# (H neutral at pH 7), plus N-terminus +1 / C-terminus -1 (node columns 20 / 21), summed per residue, class = sign at
# +-0.5 -- the loader has no model predictions.
QUARTET_SALT = 40961
QUARTET_POOL_SALT = 40963
QUARTET_COUNT = 128
QUARTET_POOL = 2048
QUARTET_MARGIN = 1.0
QUARTET_ATTEMPTS = 8
QUARTET_DRAWS = 4096
QUARTET_FIELDS = ("quartet_idx", "quartet_mask")
QUARTET_TYPE_CHARGE = np.array([{"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0}.get(x, 0.0) for x in ALPHABET], np.float32)
# per-process pool cache (threaded loader; pools are deterministic per complex, so a duplicate computation is harmless)
QUARTET_POOLS = {}
QUARTET_STATS = {"complexes": 0, "with_general": 0, "with_chemical": 0, "without": 0}
QUARTET_LOCK = threading.Lock()


def quartet_classes(nodes):
    """(m,) int8 charge class -1 / 0 / +1 from node rows (m, F): residue-type charge (D/E -1, K/R +1, else 0) + N-terminus
    (column 20) +1 - C-terminus (column 21) 1, thresholded at +-0.5."""
    nodes = np.asarray(nodes); aa = residue_types(nodes); charge = np.where(aa >= 0, QUARTET_TYPE_CHARGE[np.maximum(aa, 0)], 0.0)
    if nodes.shape[1] > 21: charge = charge + (nodes[:, 20] > 0.5) - (nodes[:, 21] > 0.5)
    return np.where(charge >= 0.5, 1, np.where(charge <= -0.5, -1, 0)).astype(np.int8)


def quartet_support(r, active, classes):
    """pairing-rank-v1 core.graph restricted to what the sampler reads: native (m, m) bool = every <= 10 A table pair with
    both endpoints active; oriented surface contacts (ci, cj) with chain[ci] <= chain[cj]; chain codes; classes."""
    r = cross_contacts(r)
    m = len(r["rsa"]); active = np.asarray(active, bool)[:m]; chain = np.asarray(interaction_sides(r))
    native = np.zeros((m, m), bool); keep = (r["d"] <= CUTOFF_A) & active[r["i"]] & active[r["j"]]
    i, j = r["i"][keep], r["j"][keep]; native[i, j] = True; native[j, i] = True
    surface = active & (np.nan_to_num(r["rsa"][:, 1], nan=0.0) >= SURFACE_RSA); contact = surface[i] & surface[j]
    ci, cj = i[contact], j[contact]; swap = chain[ci] > chain[cj]; ci, cj = np.where(swap, cj, ci), np.where(swap, ci, cj)
    return {"native": native, "ci": ci.astype(np.int64), "cj": cj.astype(np.int64), "chain": chain, "qclass": np.asarray(classes)}


def quartet_pool(g, rng, limit=QUARTET_POOL):
    """(general (G, 4), chemical (C, 4)) int32 quartet pools: pairing-rank-v1 core.quartet_pool, unchanged in its draws."""
    ci, cj = g["ci"], g["cj"]
    general, chemical = [], []
    if len(ci) < 2:
        return np.empty((0, 4), np.int32), np.empty((0, 4), np.int32)
    qclass, ch, native = g["qclass"], g["chain"], g["native"]
    groups = {}
    for p, (i, j) in enumerate(zip(ci, cj)):
        if qclass[i] or qclass[j]:
            groups.setdefault((int(ch[i]), int(ch[j]), int(qclass[i]), int(qclass[j])), []).append(p)
    groups = [np.asarray(v) for v in groups.values() if len(v) >= 2]
    for mode in ("general", "chemical"):
        rows = []
        for attempt in range(QUARTET_ATTEMPTS):
            if mode == "general":
                a, b = rng.integers(len(ci), size=(2, QUARTET_DRAWS))
            elif groups:
                pairs = []
                for group in groups:
                    pairs.append(group[rng.integers(len(group), size=(2, max(64, QUARTET_DRAWS // len(groups))))])
                a, b = np.concatenate(pairs, 1)
            else:
                break
            i, j, k, l = ci[a], cj[a], ci[b], cj[b]
            good = (i != k) & (j != l) & (ch[i] == ch[k]) & (ch[j] == ch[l])
            good &= ~native[i, l] & ~native[k, j]
            rows.extend(np.stack((i[good], j[good], k[good], l[good]), 1))
            if len(rows) >= limit * 2:
                break
        if rows:
            rows = np.unique(np.asarray(rows, np.int32), axis=0)
            if len(rows) > limit:
                rows = rows[rng.choice(len(rows), limit, replace=False)]
        else:
            rows = np.empty((0, 4), np.int32)
        if mode == "general": general = rows
        else: chemical = rows
    return np.asarray(general, np.int32).reshape(-1, 4), np.asarray(chemical, np.int32).reshape(-1, 4)


def quartet_check(g, q, chemical=False):
    """pairing-rank-v1 core.validate_quartets (raises AssertionError)."""
    if not len(q): return
    i, j, k, l = q.T
    assert np.all(g["native"][i, j] & g["native"][k, l])
    assert not np.any(g["native"][i, l] | g["native"][k, j])
    assert np.all((i != k) & (j != l))
    assert np.all((g["chain"][i] == g["chain"][k]) & (g["chain"][j] == g["chain"][l]))
    if chemical:
        c = g["qclass"]
        assert np.all((c[i] == c[k]) & (c[j] == c[l]) & ((c[i] != 0) | (c[j] != 0)))


def quartet_pools(r, cid, nodes, active):
    """Cached deterministic (general, chemical) pools of one complex (stream [QUARTET_POOL_SALT, crc32(id)]), validated once."""
    cache_key = cid if "side" not in r else (cid, np.asarray(r["side"], np.int64).tobytes())
    pools = QUARTET_POOLS.get(cache_key)
    if pools is None:
        g = quartet_support(r, active, quartet_classes(nodes))
        general, chemical = quartet_pool(g, np.random.default_rng([QUARTET_POOL_SALT, zlib.crc32(cid.encode())]))
        quartet_check(g, general); quartet_check(g, chemical, True)
        pools = QUARTET_POOLS[cache_key] = (general, chemical)
    return pools


def quartet_draw(general, chemical, rng, count=QUARTET_COUNT):
    """(idx (count, 4) int32, mask (count,) float32): pairing-rank-v1 core.sample's quartet rows (with replacement)."""
    quads = np.zeros((count, 4), np.int32); qm = np.zeros(count, np.float32)
    if len(general):
        n = count // 2 if len(chemical) else count
        quads[:n] = general[rng.integers(len(general), size=n)]; qm[:n] = 1
        if len(chemical):
            quads[n:] = chemical[rng.integers(len(chemical), size=count - n)]; qm[n:] = 1
    elif len(chemical):
        quads[:] = chemical[rng.integers(len(chemical), size=count)]; qm[:] = 1
    return quads, qm


def quartet_fields(r, cid, nodes, active, count, rng):
    general, chemical = quartet_pools(r, cid, nodes, active); idx, qm = quartet_draw(general, chemical, rng, count)
    with QUARTET_LOCK:
        QUARTET_STATS["complexes"] += 1; QUARTET_STATS["with_general"] += int(len(general) > 0)
        QUARTET_STATS["with_chemical"] += int(len(chemical) > 0); QUARTET_STATS["without"] += int(not len(general) and not len(chemical))
    return idx, qm


def quartet_terms(p, z, idx, mask, valid, margin=QUARTET_MARGIN):
    """(loss, accuracy, covered) on residue embeddings z (B, n, W), quartets idx (B, Q, 4) int, mask (B, Q), valid (B,):
    delta = s_ij + s_kl - s_il - s_kj (aux_redge logits); loss = mean softplus(margin - delta), accuracy = mean [delta > 0],
    per complex over its masked quartets, then over valid complexes with at least one; covered = that complex fraction."""
    import jax
    import jax.numpy as jnp
    rows = jnp.arange(z.shape[0])[:, None, None]; i, j, k, l = (idx[..., c] for c in range(4))
    za = z[rows, jnp.stack((i, k, i, k), axis=-1)]; zb = z[rows, jnp.stack((j, l, l, j), axis=-1)]  # (B, Q, 4, W)
    s = pair_logits_from(p, za, zb); delta = s[..., 0] + s[..., 1] - s[..., 2] - s[..., 3]
    m = mask * jnp.asarray(valid, mask.dtype)[:, None]; n = jnp.sum(m, axis=1); counted = n > 0; c = jnp.maximum(jnp.sum(counted), 1)
    per = lambda value: jnp.sum(jnp.where(counted, jnp.sum(value * m, axis=1) / jnp.maximum(n, 1), 0.0)) / c
    return per(jax.nn.softplus(margin - delta)), per((delta > 0).astype(z.dtype)), jnp.sum(counted) / jnp.maximum(jnp.sum(jnp.asarray(valid, mask.dtype)), 1)


def quartet_distill_terms(p, z_free, z_bound, idx, mask, valid):
    """quartet-distill-v1 (2026-11-22): component distillation of the residue quartet. For each quartet (i, j, k, l) the four pair
    logits s_ij, s_kl, s_il, s_kj of the unmasked free branch z_free (B, n, W) are pulled toward sigmoid(stop_gradient(the same
    pair logits of the bound branch z_bound)): mean BCE over the four components, per complex over its masked quartets, then over
    valid complexes with at least one (as quartet_terms). The quartet delta fixes only s_ij + s_kl - s_il - s_kj; this anchors
    each component's level to the bound pass (teacher = same parameters, same step; no gradient through the bound logits)."""
    import jax
    import jax.numpy as jnp
    import optax
    rows = jnp.arange(z_free.shape[0])[:, None, None]; i, j, k, l = (idx[..., c] for c in range(4))
    left, right = jnp.stack((i, k, i, k), axis=-1), jnp.stack((j, l, l, j), axis=-1)
    student = pair_logits_from(p, z_free[rows, left], z_free[rows, right])
    teacher = jax.nn.sigmoid(jax.lax.stop_gradient(pair_logits_from(p, z_bound[rows, left], z_bound[rows, right])))
    per_quartet = jnp.mean(optax.sigmoid_binary_cross_entropy(student, teacher), axis=-1)  # (B, Q)
    m = mask * jnp.asarray(valid, mask.dtype)[:, None]; n = jnp.sum(m, axis=1); counted = n > 0
    return jnp.sum(jnp.where(counted, jnp.sum(per_quartet * m, axis=1) / jnp.maximum(n, 1), 0.0)) / jnp.maximum(jnp.sum(counted), 1)


def quartet_provenance(weight, count, distill=0.0):
    if not weight: return {}
    return {"quartet_rank": {"weight": float(weight), "count": int(count), "general": int(count) // 2, "chemical": int(count) - int(count) // 2,
        "pool_cap": QUARTET_POOL, "margin": QUARTET_MARGIN, "contact_A": CUTOFF_A, "surface_rsa_min": SURFACE_RSA, "salt": QUARTET_SALT, "pool_salt": QUARTET_POOL_SALT,
        **({"component_distill": {"weight": float(distill), "definition": "quartet-distill-v1: mean over the 4 quartet components of "
            "BCE(free pair logit, sigmoid(stop_gradient(bound pair logit))), unmasked free and bound residue embeddings, per complex then over complexes "
            "(production_residue.quartet_distill_terms); aux slot 23 = unweighted term"}} if distill else {}),
        "embeddings": "unmasked free-branch residue embeddings (aux_redge norm), full gradient into the encoder",
        "charge_classes": "residue type D/E -1, K/R +1, else 0 (H neutral at pH 7) + N-terminus +1 / C-terminus -1 (node columns 20 / 21), sign at +-0.5 "
                          "(pairing-rank-v1 used predicted free pKa at pH 7; not available in the loader)",
        "definition": "native contacts i-j, k-l (<= 10 A table, surface endpoints), crossed i-l, k-j absent from the complete <= 10 A table, same oriented "
                      "chain pair, distinct endpoints; loss = mean softplus(1 - (s_ij + s_kl - s_il - s_kj)) per complex, then over complexes with >= 1 "
                      "quartet (others masked for this term); sampler = pairing-rank-v1 core.quartet_pool / sample (production_residue.quartet_*)",
        "history": ["pinder_quartet_softplus", "pinder_quartet_accuracy", "pinder_quartet_covered"]}}


# ---------------------------------------------------------------- quartet-rank-v2 (2026-11-19): cross-complex CHAIN quartets
# --chain-quartet-weight Lc (default 0 = off: no metadata, no regrouping, no batch fields, objective unchanged). For two
# same-class complexes x1 = A1-B1 and x2 = A2-B2 of one training batch, with S(A, B) the soft top-k pooled free-branch
# edge-head logit over every surface pair a in A, b in B:
#   S = tau * logsumexp(s_ab / tau) - tau * log(k)   (tau CHAIN_TAU 1, k CHAIN_K 32; s = aux_redge pair_logits_from on the
#   UNMASKED free-branch residue embeddings of the existing pass; surface = free RSA >= SURFACE_RSA, real node; other pairs
#   at CHAIN_MASK_LOGIT before the LSE)
#   loss = mean over the batch's usable quartets of softplus(CHAIN_MARGIN - (S(A1,B1) + S(A2,B2) - S(A1,B2) - S(A2,B1))).
# Free-branch tokens of a chain do not depend on its partner (cross-chain edges masked; exact radius graph; verified
# 0.0 change in test_quartet2), so crossed scores reuse the tokens of the pass; per-chain additive scores cancel exactly.
# Roles: heteromer / homomer A = chain code 0, B = chain code 1; Ab/Ag A = the antibody = the one UNDEFINED-UniProt chain
# (score_masked2 ROLE: index in the chain-name-sorted id = graph chain code), B = the antigen; Ab/Ag without exactly one
# UNDEFINED chain and complexes missing from the pool table: class -1 (never paired). Classes = pool tsv `stratum`.
# Pairs (host side, per training batch, stream [CHAIN_SALT, seed, epoch, batch number]): unordered slot pairs of the same
# class, minus false-negative guard skips (same pool `group` cluster, or any shared non-UNDEFINED UniProt between the two
# complexes, which covers A1/A2 and B1/B2), then min(count, available) drawn without replacement.
# Batch regrouping (chain_regroup): within each size bucket of the epoch's plans, role-valid Ab/Ag complexes are moved by
# position swaps into n // abag_min batches (sizes as equal as possible, each >= abag_min), preferring the batches that
# already hold the most Ab/Ag; every batch keeps its size, bucket and visited set (a permutation of the epoch's slots).
CHAIN_SALT = 40967
CHAIN_COUNT = 16
CHAIN_TAU = 1.0
CHAIN_K = 32
CHAIN_ABAG_MIN = 2
CHAIN_MARGIN = 1.0
CHAIN_MASK_LOGIT = -1e9
CHAIN_FIELDS = ("chain_role", "chain_quartet")
CHAIN_CLASS_NAMES = ("hetero", "homo", "abag")  # codes = STRATA
CHAIN_SLOTS = 10  # aux values: loss, accuracy, quartets, softplus sum, correct x 3 classes, count x 3 classes


def chain_name(label):
    """score_masked2.chain_name: 'B12' -> 'B-12', 'A1' -> 'A'."""
    import re
    base, n = re.match(r"^(.*?)(\d+)$", label).groups(); return base if int(n) == 1 else f"{base}-{n}"


def chain_uniprot(cid):
    """score_masked2.chain_uniprot: UniProt ids in chain-name order (= graph chain codes 0, 1)."""
    sides = [(chain_name(s.split("__")[1].rsplit("_", 1)[0]), s.rsplit("_", 1)[1]) for s in cid.split("--")]
    return tuple(u for _, u in sorted(sides))


def chain_pool_path(root, manifest):
    """The pool table of the training manifest (pool-v5: manifest['pool']), else pool-v4 pinder.tsv."""
    pool = manifest.get("pool") if isinstance(manifest, dict) else None
    return Path(pool) if pool else Path(root) / "training/pool-v4/pinder.tsv"


def chain_metadata(pool_tsv):
    """{id: (class code (STRATA) or -1, A-side chain code or -1, group, (UniProt chain 0, UniProt chain 1))}."""
    import csv
    out = {}
    with open(pool_tsv) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            cid = row["id"]; code = STRATA.get(row["stratum"], -1)
            if row.get("side_a", "") != "":
                role = int(row["side_a"]); uni = json.loads(row["uniprots"])
                if role not in (0, 1) or not isinstance(uni, list) or not uni or any(not isinstance(u, str) for u in uni):
                    raise ValueError("invalid explicit side role / UniProt guard metadata")
                uni = tuple(uni)
            else:
                uni = chain_uniprot(cid); role = 0 if code in (0, 1) else -1
            if code == STRATA["Ab/Ag"] and row.get("side_a", "") == "":
                if uni.count("UNDEFINED") == 1: role = uni.index("UNDEFINED")
                else: code = -1
            group = frozenset(json.loads(row["source_groups"])) if row.get("source_groups") else row["group"]
            out[cid] = (code, role, group, uni)
    return out


def chain_guard(m1, m2):
    """None if the complexes may be crossed, else the skip reason ('group' or 'uniprot')."""
    if isinstance(m1[2], frozenset) or isinstance(m2[2], frozenset):
        g1 = m1[2] if isinstance(m1[2], frozenset) else {m1[2]}
        g2 = m2[2] if isinstance(m2[2], frozenset) else {m2[2]}
        if g1 & g2: return "group"
    elif m1[2] == m2[2]: return "group"
    shared = (set(m1[3]) & set(m2[3])) - {"UNDEFINED"}
    return "uniprot" if shared else None


def chain_stats():
    return {"batches": 0, "pairs_same_class": [0, 0, 0], "skipped_group": [0, 0, 0], "skipped_uniprot": [0, 0, 0], "drawn": [0, 0, 0],
            "batches_abag_ge2": 0, "abag_slots": 0, "unclassed_slots": 0}


def chain_quartet_batch(ids, size, meta, count, rng, stats=None):
    """(chain_role (size,) int32: A-side chain code per slot, -1 = unusable / padding; chain_quartet (count, 4) int32 rows
    (x1, x2, class, ok)) for one training batch of `ids` in slot order."""
    role = np.full(size, -1, np.int32); code = np.full(size, -1, np.int32)
    for slot, cid in enumerate(ids):
        m = meta.get(cid)
        if m is not None and m[0] >= 0: code[slot], role[slot] = m[0], m[1]
    pairs = []
    if stats is not None:
        stats["batches"] += 1; stats["abag_slots"] += int(np.sum(code == 2)); stats["unclassed_slots"] += int(np.sum(code[:len(ids)] < 0))
        stats["batches_abag_ge2"] += int(np.sum(code == 2) >= 2)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if code[i] < 0 or code[i] != code[j]: continue
            c = int(code[i]); why = chain_guard(meta[ids[i]], meta[ids[j]])
            if stats is not None:
                stats["pairs_same_class"][c] += 1
                if why: stats[f"skipped_{why}"][c] += 1
            if why is None: pairs.append((i, j, c))
    out = np.zeros((int(count), 4), np.int32)
    if pairs:
        pick = np.sort(rng.choice(len(pairs), min(int(count), len(pairs)), replace=False))
        for r, q in enumerate(pick):
            out[r] = (*pairs[q], 1)
            if stats is not None: stats["drawn"][pairs[q][2]] += 1
    return role, out


def chain_regroup(plans, meta, bucket_of, minimum=CHAIN_ABAG_MIN):
    """(plans', info): plans with each bucket's role-valid Ab/Ag complexes swapped into n // minimum batches (>= minimum
    each); slot exchanges inside a bucket only, so batch sizes, buckets and the visited multiset are unchanged."""
    minimum = int(minimum)
    if minimum < 2: raise ValueError("chain_regroup needs minimum >= 2")
    new = [list(b) for b in plans]; abag = lambda cid: meta.get(cid, (-1,))[0] == STRATA["Ab/Ag"]
    buckets = {}
    for index, ids in enumerate(new):
        names = {bucket_of[cid] for cid in ids}
        if len(names) != 1: raise AssertionError(("mixed-bucket plan", index, sorted(names)))
        buckets.setdefault(names.pop(), []).append(index)
    info = {"minimum": minimum, "abag": 0, "moved": 0, "abag_batches": 0, "unpaired_abag": 0, "buckets": {}}
    for name, indices in buckets.items():
        count = {b: sum(abag(c) for c in new[b]) for b in indices}; n = sum(count.values()); info["abag"] += n
        if n < minimum:
            info["unpaired_abag"] += n; info["buckets"][name] = {"abag": n, "groups": 0, "moved": 0}; continue
        longest = max(len(new[b]) for b in indices)
        groups = max(min(n // minimum, len(indices)), -(-n // longest), 1)
        sizes = [n // groups + (1 if g < n % groups else 0) for g in range(groups)]
        order = sorted(indices, key=lambda b: (-count[b], indices.index(b)))
        targets = []; free = list(order)
        for size in sizes:  # largest sizes first (sizes are non-increasing)
            pick = next((b for b in free if len(new[b]) >= size), None)
            if pick is None: raise AssertionError(("no batch can hold an Ab/Ag group", name, size))
            targets.append((pick, size)); free.remove(pick)
        quota = dict(targets); donors = []; receivers = []
        for b in indices:
            slots = [s for s, c in enumerate(new[b]) if abag(c)]
            keep = quota.get(b, 0)
            donors += [(b, s) for s in slots[keep:]]
            if keep > len(slots): receivers += [(b, s) for s, c in enumerate(new[b]) if not abag(c)][:keep - len(slots)]
        if len(donors) != len(receivers): raise AssertionError(("regroup imbalance", name, len(donors), len(receivers)))
        for (db, ds), (rb, rs) in zip(donors, receivers): new[db][ds], new[rb][rs] = new[rb][rs], new[db][ds]
        info["moved"] += len(donors); info["abag_batches"] += len(targets)
        info["buckets"][name] = {"abag": n, "groups": len(targets), "sizes": sizes, "moved": len(donors)}
    return new, info


def chain_sides(nodes, node_mask, rsa_free, role, sides=None):
    """(side A, side B) (B, n) bool masks: real surface residues (free RSA >= SURFACE_RSA) on the A-side chain code role[b]
    and on the other side; empty for role -1. Optional sides (B, n) overrides the legacy physical chain column -2."""
    import jax.numpy as jnp
    chain = nodes[..., -2] if sides is None else sides
    base = (node_mask > 0) & (rsa_free >= SURFACE_RSA) & (role >= 0)[:, None]
    r = role.astype(chain.dtype)[:, None]
    return base & (chain == r), base & (chain == 1 - r)


def chain_pool(p, za, ma, zb, mb, tau=CHAIN_TAU, k=CHAIN_K):
    """S = tau * logsumexp(s_ab / tau) - tau * log(k) over the pairs ma[a] & mb[b] (s = aux_redge logits)."""
    import jax
    import jax.numpy as jnp
    s = pair_logits_from(p, za[:, None, :], zb[None, :, :]) / tau
    s = jnp.where(ma[:, None] & mb[None, :], s, CHAIN_MASK_LOGIT)
    return tau * (jax.nn.logsumexp(s) - jnp.log(float(k)))


def chain_quartet_terms(p, z, side_a, side_b, quartets, valid, tau=CHAIN_TAU, k=CHAIN_K, margin=CHAIN_MARGIN):
    """(loss, accuracy, quartets, softplus sum, correct per class (3,), count per class (3,)) for z (B, n, W) free
    embeddings, side masks (B, n), quartets (Q, 4) rows (x1, x2, class, ok), valid (B,). Native S for every slot, crossed
    S(A_x1, B_x2) and S(A_x2, B_x1) per quartet (B + 2Q pooled scores, sequential with rematerialisation). A quartet counts
    when ok and both complexes are valid with non-empty A and B sides; loss / accuracy are means over counted quartets."""
    import jax
    import jax.numpy as jnp
    b = z.shape[0]; q = quartets.shape[0]; x1, x2, cls, ok = (quartets[:, c] for c in range(4))
    xa = jnp.concatenate((jnp.arange(b), x1, x2)); xb = jnp.concatenate((jnp.arange(b), x2, x1))

    def one(pair):
        a, c = pair; return chain_pool(p, z[a], side_a[a], z[c], side_b[c], tau, k)
    S = jax.lax.map(jax.checkpoint(one), (xa, xb))
    native, c12, c21 = S[:b], S[b:b + q], S[b + q:]
    full = jnp.any(side_a, axis=1) & jnp.any(side_b, axis=1) & jnp.asarray(valid, bool)
    w = ((ok > 0) & full[x1] & full[x2]).astype(z.dtype); n = jnp.sum(w)
    delta = native[x1] + native[x2] - c12 - c21
    sp = jax.nn.softplus(margin - delta) * w; correct = (delta > 0).astype(z.dtype) * w
    per = jnp.stack([(cls == c).astype(z.dtype) for c in range(3)])
    return jnp.sum(sp) / jnp.maximum(n, 1.0), jnp.sum(correct) / jnp.maximum(n, 1.0), n, jnp.sum(sp), per @ correct, per @ w


def chain_provenance(weight, count, tau, k, abag_minimum, pool_tsv):
    if not weight: return {}
    return {"chain_quartet": {"weight": float(weight), "count": int(count), "tau": float(tau), "k": int(k), "abag_min": int(abag_minimum), "margin": CHAIN_MARGIN,
        "salt": CHAIN_SALT, "mask_logit": CHAIN_MASK_LOGIT, "surface_rsa_min": SURFACE_RSA, "pool_tsv": str(pool_tsv), "pool_tsv_sha256": digest(Path(pool_tsv)),
        "score": "S(A, B) = tau * logsumexp(s_ab / tau) - tau * log(k) over surface pairs (free RSA >= 0.1, real nodes) a in A, b in B; s = aux_redge logits "
                 "(pair_logits_from) on the UNMASKED free-branch residue embeddings of the existing pass; full gradient into the encoder",
        "loss": "mean softplus(1 - (S(A1,B1) + S(A2,B2) - S(A1,B2) - S(A2,B1))) over the batch's quartets with ok, valid complexes and non-empty sides",
        "roles": "hetero / homo: A = chain code 0, B = chain code 1; Ab/Ag: A = antibody (the one UNDEFINED-UniProt chain, score_masked2 ROLE), B = antigen; "
                 "Ab/Ag without exactly one UNDEFINED chain: unpaired",
        "pairs": "per batch, stream [CHAIN_SALT, seed, epoch, batch]: unordered same-class slot pairs (pool tsv stratum), guard skips same `group` or any "
                 "shared non-UNDEFINED UniProt; min(count, available) drawn without replacement",
        "regroup": "per epoch, inside each size bucket: role-valid Ab/Ag complexes swapped into n // abag_min batches (>= abag_min each; slot exchanges only, "
                   "same sizes / buckets / visited set)",
        "history": ["pinder_chain_softplus", "pinder_chain_accuracy", "pinder_chain_quartets_per_batch", "pinder_chain_accuracy_{hetero,homo,abag}",
                    "pinder_chain_quartets_{hetero,homo,abag}_per_batch", "chain_quartet_counts", "chain_regroup"]}}


def provenance(root, residue_burial, edge_weight):
    out = {}
    if residue_burial: out["residue_burial"] = "PINDER burial on every residue token of the free branch vs 1 - clip(rsa_free) (residue-rsa-v1), replacing the query-site term; pKPDB unchanged (production_residue)"
    if edge_weight: out["residue_edges"] = {"weight": float(edge_weight), "pairs_per_complex": PAIRS, "surface_rsa_min": SURFACE_RSA,
                                            "definition": "aux_redge symmetric pair scorer on normalised residue tokens; (free + bound) / 2 + Siamese distillation; soft target min(1, exp(-(d - 4) / 3)) <= 10 A (production_residue)"}
    if out: out["residue_table_verification_sha256"] = ResidueTable(root).verification_sha256
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="pkatrain.production_residue"); sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build"); b.add_argument("--workers", type=int, default=70); b.add_argument("--limit", type=int)
    a = p.parse_args(argv)
    print(json.dumps(build(Path(os.environ["PKABENCH_RUNTIME"]), a.workers, a.limit), indent=1), flush=True)


if __name__ == "__main__":
    main()
