"""Legacy v5/v6c gate functions, with source/side context supplied by score.py."""
import numpy as np
from pkatrain.production_residue import interface_mask,drsa,ranking_metrics,soft
CHUNK=65536
SEED=20261031
PARTNERS=5
CONTROLS=5
STRATA=("hetero","homo","Ab/Ag")

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def logits(e, za, zb):
    """aux_redge pair logits for embedding rows za, zb (n, W), chunked."""
    out = []
    for s in range(0, len(za), CHUNK):
        a, b = za[s:s + CHUNK], zb[s:s + CHUNK]; f = np.concatenate((a * b, np.abs(a - b)), axis=1)
        out.append((gelu(f @ e["hidden"]["w"] + e["hidden"]["b"]) @ e["out"]["w"] + e["out"]["b"])[:, 0])
    return np.concatenate(out) if out else np.zeros(0, np.float32)

def mean_cross(e, za_rows, zb_rows):
    """Mean sigmoid score over every za_rows x zb_rows pair, chunked by rows of za."""
    if not len(za_rows) or not len(zb_rows): return None, 0
    total = 0.0; step = max(1, CHUNK // len(zb_rows))
    for s in range(0, len(za_rows), step):
        a = za_rows[s:s + step]; za = np.repeat(a, len(zb_rows), axis=0); zb = np.tile(zb_rows, (len(a), 1))
        total += float(sigmoid(logits(e, za, zb)).sum())
    return total / (len(za_rows) * len(zb_rows)), len(za_rows) * len(zb_rows)

def binary_metrics(y, p):
    """production_edges.binary_metrics (score_residue.py): AP (step), AUROC (trapezoid)."""
    y = np.asarray(y, float); p = np.asarray(p, float); order = np.argsort(-p, kind="stable"); yy = y[order]; pp = p[order]
    ends = np.r_[np.flatnonzero(np.diff(pp) != 0), len(pp) - 1]
    tp = np.cumsum(yy)[ends]; fp = ends + 1 - tp; positives = float(y.sum()); negatives = len(y) - positives
    ap = float(np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / positives) if positives else None
    auc = None
    if positives and negatives:
        tpr = np.r_[0, tp / positives]; fpr = np.r_[0, fp / negatives]; auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return {"average_precision": ap, "auroc": auc}

def win(true, decoy): return 1.0 if true > decoy else 0.5 if true == decoy else 0.0

def accuracy(values):
    v = np.asarray(values, float); n = len(v)
    return {"accuracy": float(v.mean()) if n else None, "comparisons": n, "binomial_se": float(np.sqrt(v.mean() * (1 - v.mean()) / n)) if n else None}

def anchor_metrics(scores, labels):
    pos, neg = scores[labels], scores[~labels]
    auc = float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))
    return auc, float(labels[int(np.argmax(scores))])

def compose(z_full, z_masked, chain, c):
    """Embeddings with chain code c read from the masked pass and every other chain from the full pass (chain-isolated free branch)."""
    return np.where((np.asarray(chain) == c)[:, None], z_masked, z_full)

def partner_code(i_cid, j_cid):
    ri, rj = ROLE[i_cid], ROLE[j_cid]
    if ri is None or rj is None: return 1, False
    return (rj if ri == 1 else 1 - rj), True

def side_patch(cid, code):
    a, b = sd.LAYOUT[cid]["contact"]; return np.unique(b if code == 1 else a)

def side_surface(cid, code):
    L = sd.LAYOUT[cid]; return L["par"] if code == 1 else L["rec"]

def hot_side(kept, cid, code):
    s = side_surface(cid, code); return s[kept[cid][s]]

def summary(win, margin=None):
    w = np.asarray(win, float); n = len(w)
    out = {"n": n, "accuracy": float(w.mean()) if n else None, "se": float(np.sqrt(w.mean() * (1 - w.mean()) / n)) if n else None}
    if margin is not None: out["margin"] = float(np.mean(margin)) if n else None
    return out

def by_stratum(records, key="win"):
    out = {"all": summary([r[key] for r in records], [r["margin"] for r in records]),
           **{s: summary([r[key] for r in records if r["si"] == s], [r["margin"] for r in records if r["si"] == s]) for s in STRATA}}
    for role in ("antibody", "antigen"):  # Ab/Ag split by the role of the chain that varies (cid's chain 1)
        sel = [r for r in records if r.get("varying_role") == role]; out[f"Ab/Ag varying {role}"] = summary([r[key] for r in sel], [r["margin"] for r in sel])
    return out

def within_edges(e, ZE, val=None):
    """(e) within-complex anchor AUROC / top-1 and (f) edge AUROC / AP / macro AP on the embeddings ZE (score_masked.py);
    val: complex subset (default every validation complex)."""
    anchors = []; ys, ss_, macro = [], [], []
    for cid in (sd.VAL if val is None else val):
        L = sd.LAYOUT[cid]; z = ZE[cid]; a, b, label = L["all"]
        if len(a):
            s = sd.logits(e, z[a], z[b]); ys.append(label); ss_.append(s)
            if label.any() and (~label).any(): macro.append(sd.binary_metrics(label, s)["average_precision"])
        r = L["r"]; iface = interface_mask(r); m = len(r["rsa"]); con = np.zeros((m, m), bool); con[r["i"], r["j"]] = True; con |= con.T
        dm = np.full((m, m), np.inf, np.float32); dm[r["i"], r["j"]] = r["d"]; dm[r["j"], r["i"]] = r["d"]; dr = drsa(r)
        for c in np.unique(r["chain"][iface]):
            rows_ = np.flatnonzero(iface & (r["chain"] == c)); cols = np.flatnonzero(iface & (r["chain"] != c))
            if not len(rows_) or not len(cols): continue
            lab = con[np.ix_(rows_, cols)]; use = lab.any(1) & (~lab).any(1)
            if not use.any(): continue
            rr = rows_[use]; sc = sd.logits(e, np.repeat(z[rr], len(cols), axis=0), np.tile(z[cols], (len(rr), 1))).reshape(len(rr), len(cols))
            gd = np.where(lab[use], soft(dm[np.ix_(rr, cols)]), 0.0); gr = gd * np.minimum(dr[rr][:, None], dr[cols][None, :])
            for k in range(len(rr)):
                auc, top = anchor_metrics(sc[k], lab[use][k]); nd, rho = ranking_metrics(sc[k], gr[k]); ndd, _ = ranking_metrics(sc[k], gd[k])
                anchors.append({"si": STRATUM[cid], "auroc": auc, "top1": top, "cid": cid, "chain": int(c), "ndcg": nd, "rho": rho, "ndcg_d": ndd})
    y, s = np.concatenate(ys), np.concatenate(ss_); bm = sd.binary_metrics(y, s)

    def agg(sel):
        x = [a_ for a_ in anchors if sel(a_)]

        def mean(k):
            v = [a_[k] for a_ in x if a_[k] is not None]; return (float(np.mean(v)) if v else None), len(v)
        (nd, nn), (rho, nr), (ndd, _) = mean("ndcg"), mean("rho"), mean("ndcg_d")
        return {"auroc": float(np.mean([a_["auroc"] for a_ in x])) if x else None, "top1": float(np.mean([a_["top1"] for a_ in x])) if x else None, "n": len(x),
                "ndcg_drsa": nd, "spearman_drsa": rho, "ndcg_distance": ndd, "n_ndcg": nn, "n_spearman": nr}
    within = {"anchors": len(anchors), "complexes": len({x["cid"] for x in anchors}), "all": agg(lambda a_: True),
              **{k: agg(lambda a_, k=k: a_["si"] == k) for k in STRATA}, "anchor_chain0": agg(lambda a_: a_["chain"] == 0), "anchor_chain1": agg(lambda a_: a_["chain"] == 1)}
    return within, {"pairs": int(len(y)), "positive_rate": float(y.mean()), "auroc": bm["auroc"], "ap": bm["average_precision"], "macro_ap": float(np.mean(macro))}

def comparisons(e, ZR, ZP, kept_hot=None, ZH=None, val=None, same=None):
    """(b) swapped partner, (c) surface-only, (d) wrong-partner controls with the fixed side read from ZR and every partner
    side (true and decoy) from ZP; (h) hotspot-only on ZH with kept_hot (both mode). val / same (min-aug-v1 altrow): complex
    subset and its same-stratum partner indices into val (default every validation complex and SAME)."""
    V = sd.VAL if val is None else val; SAME_ = SAME if same is None else same
    swap, surf, ctrl = [], [], []; matched = {"swap": 0, "surface": 0}; hswap, hctrl, th = [], [], {}; hot = kept_hot is not None
    for i, cid in enumerate(V):
        L = sd.LAYOUT[cid]; zr, zp = ZR[cid], ZP[cid]; ca, cb = L["contact"]
        vrole = None if ROLE[cid] is None else ("antibody" if ROLE[cid] == 1 else "antigen")
        if len(ca) and SAME_[i]:  # (b)
            tc = float(sd.sigmoid(sd.logits(e, zr[ca], zp[cb])).mean()); rng = np.random.default_rng([SEED, i])
            for j in SAME_[i]:
                other = V[j]; code, rm = partner_code(cid, other); patch = side_patch(other, code)
                if not len(patch): continue
                bp = rng.choice(patch, len(ca)); d = float(sd.sigmoid(sd.logits(e, zr[ca], ZP[other][bp])).mean())
                swap.append({"si": STRATUM[cid], "win": sd.win(tc, d), "margin": tc - d, "varying_role": vrole}); matched["swap"] += rm
        if hot:
            d0, _ = sd.mean_cross(e, ZH[cid][hot_side(kept_hot, cid, 0)], ZH[cid][hot_side(kept_hot, cid, 1)])
            if d0 is not None:
                th[cid] = d0
                for j in SAME_[i]:
                    other = V[j]; code, _ = partner_code(cid, other)
                    d, _ = sd.mean_cross(e, ZH[cid][hot_side(kept_hot, cid, 0)], ZH[other][hot_side(kept_hot, other, code)])
                    if d is not None: hswap.append({"si": STRATUM[cid], "win": sd.win(th[cid], d), "margin": th[cid] - d})
        if len(L["all"][0]) and SAME_[i]:  # (c)
            t3 = sd.mean_cross(e, zr[L["rec"]], zp[L["par"]])[0]; other = V[SAME_[i][0]]; code, rm = partner_code(cid, other)
            d, _ = sd.mean_cross(e, zr[L["rec"]], ZP[other][side_surface(other, code)])
            if t3 is not None and d is not None: surf.append({"si": STRATUM[cid], "win": sd.win(t3, d), "margin": t3 - d, "varying_role": vrole}); matched["surface"] += rm
    hetero = [c for c in V if STRATUM[c] == "hetero"]; rng = np.random.default_rng(SEED + 1)

    def hot_control(kind, cid, A_code, k, B_code):
        if not hot: return
        A = ZH[cid][hot_side(kept_hot, cid, A_code)]; t = sd.mean_cross(e, A, ZH[cid][hot_side(kept_hot, cid, 1 - A_code)])[0]
        d = sd.mean_cross(e, A, ZH[k][hot_side(kept_hot, k, B_code)])[0]
        if t is not None and d is not None: hctrl.append({"kind": kind, "win": sd.win(t, d), "margin": t - d})
    for cid in hetero:  # (d) score_masked.py order and draws
        if not len(sd.LAYOUT[cid]["all"][0]): continue
        A = ZR[cid][sd.LAYOUT[cid]["rec"]]; t = sd.mean_cross(e, A, ZP[cid][sd.LAYOUT[cid]["par"]])[0]; ub = UNIPROT[cid][1]
        unrelated = [k for k in hetero if k != cid and UNIPROT[k][1] != ub]
        for k in rng.choice(unrelated, min(CONTROLS, len(unrelated)), replace=False):
            d = sd.mean_cross(e, A, ZP[k][side_surface(k, 1)])[0]
            if d is not None: ctrl.append({"kind": "different_protein", "win": sd.win(t, d), "margin": t - d})
            hot_control("different_protein", cid, 0, k, 1)
        if ub == "UNDEFINED": continue
        same = [(k, c) for k in hetero if k != cid for c in (0, 1) if UNIPROT[k][c] == ub]
        for n in (rng.choice(len(same), min(CONTROLS, len(same)), replace=False) if same else []):
            k, c = same[n]; B = ZP[k][side_surface(k, c)]
            if not len(B): continue
            d = sd.mean_cross(e, A, B)[0]; ctrl.append({"kind": "same_uniprot", "win": sd.win(t, d), "margin": t - d})
            hot_control("same_uniprot", cid, 0, k, c)
    abag = [c for c in V if ROLE[c] is not None]
    for cid in abag:  # antigen fixed (ZR), antibody swapped (ZP)
        ab = ROLE[cid]; ag = 1 - ab; A = ZR[cid][side_surface(cid, ag)]; B = ZP[cid][side_surface(cid, ab)]
        if not len(A) or not len(B): continue
        t = sd.mean_cross(e, A, B)[0]; others = [k for k in abag if k != cid and UNIPROT[k][1 - ROLE[k]] != UNIPROT[cid][ag]]
        for k in rng.choice(others, min(CONTROLS, len(others)), replace=False):
            Bk = ZP[k][side_surface(k, ROLE[k])]
            if not len(Bk): continue
            d = sd.mean_cross(e, A, Bk)[0]; ctrl.append({"kind": "abag_wrong_antibody", "win": sd.win(t, d), "margin": t - d})
            hot_control("abag_wrong_antibody", cid, ag, k, ROLE[k])
    kinds = ("different_protein", "same_uniprot", "abag_wrong_antibody")
    return {"swap_same_stratum": {**by_stratum(swap), "role_matched_comparisons": matched["swap"]},
            "surface_same_stratum": {**by_stratum(surf), "role_matched_comparisons": matched["surface"]},
            "wrong_partner": {k: summary([r["win"] for r in ctrl if r["kind"] == k], [r["margin"] for r in ctrl if r["kind"] == k]) for k in kinds},
            "hotspot_only": None if not hot else {
                "complexes_scored": len(th), "mean_true_score": float(np.mean(list(th.values()))) if th else None, "swap_same_stratum": by_stratum(hswap),
                "wrong_partner": {k: summary([r["win"] for r in hctrl if r["kind"] == k], [r["margin"] for r in hctrl if r["kind"] == k]) for k in kinds}}}
