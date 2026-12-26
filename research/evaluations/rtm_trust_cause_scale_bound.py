"""R1782. Oracle envelope across eight frozen settings and no read."""

import json
from itertools import product

import numpy as np
import rtm_trust_cause_scale_score as prior
import torch

trial, base, fit = prior.trial, prior.base, prior.fit
LOCK = "f2eec8c9dcd94e31f0372817f90231ab64e358655f0d5b57e3295137ea0ae749"


def extremes(p, y):
    assert np.isin(y, [0, 1]).all()
    return np.where(y == 1, p.max(axis=0), p.min(axis=0))


def bounds(p, y, a, mass):
    assert p.ndim == y.ndim + 2 and p.shape[1:] == (2, *y.shape)
    assert a.shape == (*y.shape, len(mass)) and np.all(mass >= 0)
    assert 0 <= a.min() <= a.max() <= 1 and 0 <= p.min() <= p.max() <= 1
    np.testing.assert_allclose(mass.sum(), 1, atol=1e-12, rtol=0)
    # Enumerate the path weights and independently reconstruct from their moments.
    means = np.stack([a @ mass, (a**2) @ mass])

    def moment_loss(v):
        err = v[0] - y
        diff = v[1] - v[0]
        return err**2 + 2 * err * diff * means[0] + diff**2 * means[1]

    def path(v):
        return v[0, ..., None] + (v[1] - v[0])[..., None] * a

    fixed = np.stack([moment_loss(v) for v in p])
    lo = np.ones_like(a)
    hi = np.zeros_like(a)
    brute = np.ones_like(a)
    for i, v in enumerate(p):
        z = path(v)
        lo = np.minimum(lo, z)
        hi = np.maximum(hi, z)
        loss = (z - y[..., None]) ** 2
        np.testing.assert_allclose(loss @ mass, fixed[i], atol=1e-12, rtol=0)
        brute = np.minimum(brute, loss)
    oracle = ((np.where(y[..., None] == 1, hi, lo) - y[..., None]) ** 2) @ mass
    np.testing.assert_allclose(oracle, brute @ mass, atol=1e-12, rtol=0)
    best = extremes(p, y)
    relaxed = moment_loss(best)
    np.testing.assert_allclose(
        relaxed, ((path(best) - y[..., None]) ** 2) @ mass, rtol=0, atol=1e-12
    )
    assert np.all(relaxed <= oracle + 1e-12) and np.all(oracle <= fixed.min(0) + 1e-12)
    return fixed, oracle, relaxed


def report():
    assert trial.reader.sha(trial.PATH) == LOCK
    _, held = trial.reader.inputs()
    _, index, y, valid, groups, _ = prior.audit.timing.inputs()
    off = held[3][:2]
    with np.load(trial.PATH, allow_pickle=False) as f:
        p = f["prob"]
        trial.verify(p, off, index < 1)
        policy = f["policy"]
        np.testing.assert_array_equal(policy, groups[1][2]["direct"])
    a = fit.coefficients(index, held[2], policy)
    m = fit.moments(a)
    cand = np.concatenate((p[0].reshape(8, 2, *y.shape), off[None]))
    fixed, oracle, relaxed = bounds(cand, y, a, fit.early.MASS)
    for v, c in zip(cand, fixed, strict=True):
        np.testing.assert_allclose(c, base.costs(v, y, m), rtol=0, atol=1e-12)
    direct = {
        "".join(map(str, ix)): base.costs(p[1][ix], y, m)
        for ix in product(range(2), repeat=3)
    }
    panels = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        ix = np.flatnonzero(valid[start : start + 128]) + start
        assert y[ix].size == 4096
        ref = {
            "off": float(fixed[-1, ix].mean()),
            **{k: float(v[ix].mean()) for k, v in direct.items()},
        }
        best = min(ref.values())
        panel = {"reference": ref, "best": min(ref, key=ref.get), "n": int(y[ix].size)}
        for label, x in (("oracle", oracle), ("relaxed", relaxed)):
            loss = float(x[ix].mean())
            panel[label] = {
                "loss": loss,
                "upperVsOff": ref["off"] - loss,
                "upperVsBest": best - loss,
                "excluded": bool(best - loss + 1e-12 < 0.0005),
            }
        panels[name] = panel
    return {
        "run": 1782,
        "source": LOCK,
        "panels": panels,
        "newTargets": 0,
        "predictionHeld": any(p["relaxed"]["excluded"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
