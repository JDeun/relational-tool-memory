"""R2969–2975. Vary delivery variance cost at train time, keep one-path inference."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_dispersion as prior
import torch

prev, signed = prior.prev, prior.signed
COSTS = (0, 1, 2)
METHODS = tuple(f"{k}/{m}" for k in COSTS for m in signed.NAMES)


def mean_stats(x, z, d, before, y, w):
    avg = np.einsum("hspmt,p->hsmt", before, w)
    residual = avg - y[:, None, None]
    design = x * d[..., None] * w[None, None, :, None, None]
    stats = []
    for i in range(z.shape[-2]):
        u = np.einsum("hspi,hsptj->hstij", z[:, :, :, i], design).reshape(-1, 80)
        stats.append((u.T @ u, -u.T @ residual[:, :, i].ravel()))
    return tuple(np.stack(v) for v in zip(*stats, strict=True))


def solve(g, r, base, k):
    rho = np.trace(base) / 80
    if rho == 0:
        assert not g.any() and not r.any()
        return np.zeros((4, 20)), 0.0
    a = g / rho + np.eye(80)
    b = r / rho
    np.linalg.cholesky(a)
    theta = np.linalg.solve(a, b)
    err = float(np.linalg.norm(a @ theta - b) / max(1e-30, np.linalg.norm(b)))
    assert k in COSTS and err < 1e-10 and np.isfinite(theta).all()
    return theta.reshape(4, 20), err


def fit(stats, held, ref):
    train = [i for i in range(5) if i != held]
    assert len(train) == 4 and [prev.TRIALS[i] for i in train] == ref["trained"]
    g, r, u, v = (
        np.sum(col, axis=0) for col in zip(*(stats[i] for i in train), strict=True)
    )
    np.testing.assert_allclose(
        np.trace(g, axis1=1, axis2=2) / 80, ref["rho"], atol=1e-14, rtol=1e-12
    )
    weights = {}
    for k in COSTS:
        mat, vec = (g, r) if k == 1 else (u + k * (g - u), v + k * (r - v))
        pairs = [solve(a, b, c, k) for a, b, c in zip(mat, vec, g, strict=True)]
        theta = np.stack([p[0] for p in pairs])
        assert not theta[signed.OFF].any()
        theta[signed.OFF] = theta[0]
        if k == 1:
            np.testing.assert_allclose(theta, ref["theta"], rtol=0, atol=1e-12)
        weights[k] = {"theta": theta.tolist(), "errors": [p[1] for p in pairs]}
    return weights


def evaluate(row, z, weights):
    _, _, y, masks, steps, flips = row[0][1]
    p = np.concatenate(
        [signed.calculate(row, z, np.array(weights[k]["theta"]))[1] for k in COSTS], 3
    )
    checks = []
    for t in range(2):
        v = p[:, t].transpose(0, 1, 3, 2)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    parts, err = prior.split(p, y, prev.old.W)
    return (np.einsum("hsmtc,lht->hslmc", parts, masks), masks.sum(-1)), checks, err


def summarize(scores, src):
    num, den = (np.stack(q) for q in zip(*scores, strict=True))
    rows = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(prev.old.cohorts.SCHEDULES):
            for r, phase in enumerate(prev.bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                count = den[:, r, sl].sum(-1)
                ref = src["rows"][key]
                np.testing.assert_array_equal(count, ref["counts"])
                a = num[:, sl, t, r].sum(1)
                by = a / count[:, None, None]
                m = a.sum(0) / count.sum()
                np.testing.assert_allclose(
                    by[:, 7:14], np.array(ref["byTrial"])[:, -7:], atol=1e-13, rtol=0
                )
                rows[key] = {
                    "counts": count.tolist(),
                    "byTrial": by.tolist(),
                    "risks": dict(zip(METHODS, m.tolist(), strict=True)),
                }
    return rows


def report(lock):
    path = prev.ROOT / "rtm-autoresearch-2968-dispersion.json"
    assert prev.fit.model.sha(path) == lock
    src = json.loads(path.read_text())
    path = prev.ROOT / "rtm-autoresearch-2962-signed.json"
    assert prev.fit.model.sha(path) == src["source"]
    parent = json.loads(path.read_text())
    data = prev.load()
    zs = []
    stats = []
    for n, row in zip(prev.TRIALS, data, strict=True):
        ((x, _, _, residual), (original, _, y, *_)), _, d = row
        z = signed.signals(n, row)
        zs.append(z)
        before = np.concatenate([original, original[:, :, :, 1:2]], 3)
        assert (
            np.max(
                np.abs(
                    (before - y[:, None, None, None] - residual[:, :, :, None])
                    * d[:, :, :, None]
                )
            )
            < 1e-13
        )
        stats.append(
            (
                *signed.moments(x, z, d, residual, prev.old.W),
                *mean_stats(x, z, d, before, y, prev.old.W),
            )
        )
        print("moments", n, file=sys.stderr, flush=True)
    scores = []
    fits = {}
    for i, n in enumerate(prev.TRIALS):
        ref = parent["fits"][str(n)]
        weights = fit(stats, i, ref)
        score, checks, err = evaluate(data[i], zs[i], weights)
        fits[n] = {
            "trained": ref["trained"],
            "weights": weights,
            "checks": checks,
            "maxError": err,
        }
        scores.append(score)
        print("held", n, file=sys.stderr, flush=True)
    return {
        "run": 2975,
        "source": lock,
        "methods": METHODS,
        "columns": prior.COLUMNS,
        "trials": prev.TRIALS,
        "fits": fits,
        "rows": summarize(scores, src),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
