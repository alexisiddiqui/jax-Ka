"""quartet-distill-v1: component distillation of the residue quartet toward the detached bound pass."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
import optax

from pkatrain import production_residue as pr

ROOT = Path(__file__).resolve().parents[1]


def _toy(seed=0, B=2, n=10, W=64, Q=5):
    rng = np.random.default_rng(seed)
    zf = jnp.asarray(rng.normal(size=(B, n, W)), jnp.float32); zb = jnp.asarray(rng.normal(size=(B, n, W)), jnp.float32)
    idx = jnp.asarray(rng.integers(0, n, size=(B, Q, 4)), jnp.int32)
    mask = jnp.asarray([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], jnp.float32); valid = jnp.ones(B)
    return zf, zb, idx, mask, valid


def _edge_params(W=64, seed=0):
    return pr.initialize_edges({"head": {"w": jnp.zeros((W, 1), jnp.float32)}}, seed)


def test_value_matches_manual_and_teacher_is_detached():
    W = 64; p = _edge_params(W)
    zf, zb, idx, mask, valid = _toy(W=W)
    value = pr.quartet_distill_terms(p, zf, zb, idx, mask, valid)
    # manual: complex 0 only (complex 1 has no masked quartets), first 3 quartets, mean of 4 components each
    rows = []
    for q in range(3):
        i, j, k, l = (int(x) for x in idx[0, q])
        s = [pr.pair_logits_from(p, zf[0, a][None], zf[0, b][None])[0] for a, b in ((i, j), (k, l), (i, l), (k, j))]
        t = [jax.nn.sigmoid(pr.pair_logits_from(p, zb[0, a][None], zb[0, b][None])[0]) for a, b in ((i, j), (k, l), (i, l), (k, j))]
        rows.append(np.mean([float(optax.sigmoid_binary_cross_entropy(x, y)) for x, y in zip(s, t)]))
    assert np.isclose(float(value), np.mean(rows), rtol=1e-5, atol=1e-6)
    g_free, g_bound = jax.grad(lambda a, b: pr.quartet_distill_terms(p, a, b, idx, mask, valid), argnums=(0, 1))(zf, zb)
    assert float(jnp.abs(g_bound).max()) == 0.0
    assert float(jnp.abs(g_free).max()) > 0.0
    assert float(jnp.abs(g_free[1]).max()) == 0.0  # complex without masked quartets contributes nothing


def test_provenance_records_weight_only_when_on():
    assert "component_distill" not in pr.quartet_provenance(0.3, 128)["quartet_rank"]
    assert pr.quartet_provenance(0.3, 128, 0.5)["quartet_rank"]["component_distill"]["weight"] == 0.5


def test_full_objective_off_identity_and_on_adds_weighted_slot():
    probe = ROOT / "tests/quartet_distill_probe.py"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]), "PYTHONDONTWRITEBYTECODE": "1",
           "JAX_PLATFORMS": "cpu", "GQT_PARAMETER_SCALING": "1", "GQT_ATTENTION": "jax"}
    result = subprocess.run([sys.executable, str(probe), str(ROOT / "src")], capture_output=True, text=True, env=env, timeout=900)
    assert result.returncode == 0, result.stderr[-6000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["off"] == out["zero"]  # weight 0 = bit-identical objective, aux and gradient
    on, off = out["on"], out["off"]
    assert len(on["terms"]) == pr_slot() + 1 and on["terms"][pr_slot()] > 0
    assert np.isclose(on["loss"] - off["loss"], 0.5 * on["terms"][pr_slot()], rtol=1e-4, atol=1e-6)
    assert on["gradient"] != off["gradient"]


def pr_slot():
    from pkatrain.production_train import DISTILL_SLOT
    return DISTILL_SLOT
