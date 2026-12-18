"""R3353–3360. Test whether the prior probability of a return removes the bound."""

import itertools
import json
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_certificate as cert
import rtm_carry_online_budget_certificate_checks as check
import rtm_carry_online_budget_frontier as base

data = base.data
fit = base.order.fit
GRID = np.array(list(itertools.product(np.arange(5) / 4, repeat=8)))
assert GRID.shape == (390625, 8)


def split():
    assert data.sha(fit.base.base.PATH) == fit.base.INPUT
    assert data.sha(data.fit.seal.frozen.PATH) == fit.request.SOURCES[-1]
    with np.load(fit.base.base.PATH) as old, np.load(data.fit.seal.frozen.PATH) as new:
        assert tuple(old["runs"]) == data.RUNS[:-1]
        previous = old["x"][old["index"][-1, ..., -1]]
        features = np.stack([previous, new["rows"]])
    assert features.shape == (2, 2, 256, 9, 2, 8)
    change, fault, returned = np.moveaxis(features[..., 1, 5:], -1, 0)
    np.testing.assert_allclose(
        features[..., 0, 6] + change + fault + returned, 1.0, atol=1e-12, rtol=0
    )
    assert min(change.min(), fault.min(), returned.min()) >= -1e-12
    signal = returned > change + fault
    np.testing.assert_array_equal(signal[:, 0], signal[:, 1])
    return signal


def search(x, first, second, signal, ref, limit, target):
    parts = [
        base.coefficients(x, first * flag, second * flag) for flag in (~signal, signal)
    ]
    rows = {k: np.stack([p[k] for p in parts], axis=-1).reshape(2, 8) for k in parts[0]}
    for k, v in rows.items():
        np.testing.assert_allclose(
            v.reshape(2, 4, 2).sum(-1), ref["coefficients"][k], rtol=0, atol=1e-15
        )
    b, a = np.stack(list(rows.values()), axis=1)
    total = np.array([k.endswith("/all") for k in rows])
    with patch.object(base, "GRID", GRID):
        alpha, count = base.grid(b, a, total, limit)
    gain = b @ alpha - a @ (alpha**2)
    expected = dict(zip(rows, gain.tolist(), strict=True))
    # Check both signal strata by mixing probabilities, not adding logits.
    error = 0
    for r, n in enumerate(data.RUNS[5:]):
        i = r + 5
        for t, s in enumerate(data.primary.SCHEDULES):
            late = np.arange(64) >= x["nextStep"][i, :, None, None]
            code = 4 * x["corrected"][i, ..., None] + 2 * late + signal[r, t, ..., None]
            fraction = (
                np.where(late, second[r, t, ..., None], first[r, t, ..., None])
                * alpha[code]
            )
            p, q = x["first"][i, t], x["second"][i, t]
            y = x["targets"][i, :, None]
            diff = (p - y) ** 2 - ((1 - fraction) * p + fraction * q - y) ** 2
            actual = np.einsum("hp,hpt->ht", x["weight"][i, t, 0], diff)
            for j, e in enumerate(data.primary.gate.prior.ENVS):
                sl = slice(j * 128, j * 128 + 128)
                for key, m in zip(data.PHASES, x["masks"][i], strict=True):
                    tag = f"{n}/{e}/{s}/{key}"
                    error = max(
                        error, abs(float(actual[sl][m[sl]].mean()) - expected[tag])
                    )
    assert error < 1e-15
    doc = {
        "coefficients": {k: v.tolist() for k, v in rows.items()},
        "feasible": count,
        "scales": alpha.tolist(),
        "mean": float(gain[total].mean()),
        "losses": int((gain[~total] < 0).sum()),
        "maxError": error,
        "rows": expected,
    }
    if doc["mean"] < target:
        proof = cert.prove(doc, Fraction(target), limit, depth_limit=64)
        doc["proof"] = proof
        if proof["excluded"]:
            check.test(doc, proof, Fraction(target), cert.EPS, dims=8, depth_limit=64)
    return doc


def run():
    raw = check.read("3344-frontier", cert.LOCK)
    assert raw["interval"] == data.sha(base.REFERENCE)
    assert json.loads(base.REFERENCE.read_text())["source"] == data.sha(
        base.interval.fit.PATH
    )
    signal = split()
    x, rows = fit.inputs()
    old, new, _, _ = base.trial.rates(x, rows)
    with patch.object(
        base.interval.fit.previous, "output", return_value=base.interval.fit.PATH
    ):
        p, q, _ = base.order.read(fit.SEED, base.order.train.stages(x, rows))
    result = {}
    for key, first, second in (
        ("3312", old[0], new[0]),
        ("3336", p[0], q[0]),
        ("full", np.ones_like(p[0]), np.ones_like(q[0])),
    ):
        result[key] = search(
            x, first, second, signal, raw["models"][key], raw["limit"], raw["target"]
        )
    weights = x["weight"][5:, :, 0]
    total = weights.sum((2, 3))
    np.testing.assert_allclose(total, 128.0, rtol=0, atol=1e-12)
    return {
        "run": 3360,
        "source": cert.LOCK,
        "size": len(GRID),
        "target": raw["target"],
        "limit": raw["limit"],
        "probability": ((weights * signal).sum((2, 3)) / total).tolist(),
        "models": result,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
