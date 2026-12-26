"""R1715. Compare delayed correction policies with matched observation budgets."""

import sys

import numpy as np
import rtm_trust_cause_reply_adjust as fit
import rtm_trust_cause_reply_noise_score as prev
import torch

hist, seal, score = fit.hist, fit.seal, prev.score
NOISE = "06a3a433f587848d7cd45b22d5254b501f370fe699e31e10188c369de45d3942"
RATES = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5)
REFERENCE = "known_rate"


def load(lock):
    assert seal.sha(fit.PATH) == lock and seal.sha(hist.PATH) == fit.LOCK
    with np.load(fit.PATH, allow_pickle=False) as f:
        assert str(f["training"]) == hist.TRAIN and str(f["history"]) == fit.LOCK
        assert tuple(f["names"]) == fit.ARMS and f["checks"].max() <= 1e-8
        assert (f["firstGrad"] > 0).all() and np.isfinite(f["losses"]).all()
        assert f["matrix"].shape == (5, 2, 8, 8) and f["losses"].shape == (5, 512)
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        offsets = f["offset"]
    with np.load(hist.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == hist.MODES
        n = f["n"]
        out = dict(zip(hist.MODES, f["tool"], strict=True))
    ref, seen, q, z = hist.inputs(hist.noise.pairs.PATH, hist.noise.full.trial.LOCK)
    np.testing.assert_array_equal(ref, n)
    p = z[..., 1].sum(-1)
    w = hist.recover(
        q[:, None, :], hist.posterior(n)["updated"], (np.arange(8)[:, None] <= n) & seen
    )
    for kind, s in zip(fit.ARMS, offsets, strict=True):
        scale = np.exp(s[:, None, :])
        v = w * scale / (1 - w + w * scale)
        out[kind] = p[:2, None] + v * (p[2] - p[:2, None])
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
    for k in ("no_episode", "no_relation"):
        np.testing.assert_allclose(out[k], out["updated"], atol=1e-10, rtol=0)
    return n.reshape(8, 32, 64), {k: x.reshape(2, 8, 8, 32, 64) for k, x in out.items()}


def integrate(pred, y, mass):
    assert pred.shape == mass.shape == (2, 8, *y.shape)
    return ((pred - y) ** 2 * mass).sum((0, 1))


def losses(p, policy, n, y, rate):
    mass = hist.event_mass(n, rate)
    np.testing.assert_allclose(mass.sum((0, 1)), 1, atol=1e-12, rtol=0)
    values = {k: integrate(v, y, mass) for k, v in policy.items()}
    for k, r in (("trust", 0.0), ("one", 0.01), ("high", 0.25), ("omit", 0.5)):
        np.testing.assert_allclose(
            values[k], prev.expected(p[prev.name(r)], y, rate), atol=1e-10, rtol=0
        )
    values[REFERENCE] = prev.expected(p[prev.name(rate)], y, rate)
    for k in ("internal", "direct", "permuted"):
        values["old_" + k] = prev.expected(p[k], y, rate)
    return values


def summarize(data, phase, valid, novel, counts):
    def take(x):
        return x[valid].reshape(4, 2, 8, 64)

    ph = take(phase)
    stable = np.broadcast_to(np.array([False, True])[None, :, None, None], ph.shape)
    full = np.ones_like(ph, bool)
    masks = {
        "stable": stable,
        "dynamic": ~stable,
        "novel": take(np.broadcast_to(novel[..., None], phase.shape)),
    }
    masks.update({k: ph == i for i, k in enumerate(score.NAMES)})
    diff = data["updated"] - data["internal"]
    vs = {
        k: score.compare(take(v - data["internal"]), full, counts)
        for k, v in data.items()
        if k != "internal"
    }
    groups = {k: score.compare(take(diff), m, counts) for k, m in masks.items()}
    mismatch = float(diff[~valid].mean())
    update = score.compare(take(data["fixed"] - data["updated"]), full, counts)
    ok = (
        all(score.better(v) for k, v in vs.items() if k != REFERENCE)
        and mismatch >= 0
        and groups["changedRule"]["bounds"][0] > 0
        and all(
            v["n"] > 0 and v["gain"] >= 0
            for k, v in groups.items()
            if k != "unaffected"
        )
    )
    return {
        "brier": {k: float(v[valid].mean()) for k, v in data.items()},
        "vs": vs,
        "updateVsFixed": update,
        "groups": groups,
        "mismatch": mismatch,
        "pass": bool(ok),
    }


def report(lock):
    n, pred = load(lock)
    results = {}
    for label, key, p, y, phase, valid, novel, counts in prev.panels(NOISE):
        start = {"usual": 0, "shifted": 4}[label]
        sl = slice(start, start + 4)
        policy = {k: v[:, :, sl] for k, v in pred.items()}
        rows = {r: losses(p, policy, n[sl], y, r) for r in RATES}
        mix = {k: sum(rows[r][k] for r in hist.REGIMES) / 2 for k in rows[0.0]}
        out = {
            f"{r:g}": summarize(a, phase, valid, novel, counts) for r, a in rows.items()
        }
        out["mixture"] = summarize(mix, phase, valid, novel, counts)
        results[label] = out
    return {
        "run": 1715,
        "source": lock,
        "archive": key,
        "newTargets": 0,
        "primary": "mixture",
        "panels": results,
        "pass": all(p["mixture"]["pass"] for p in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
