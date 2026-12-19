"""R2913–2919. Leave out entire archived trials when learning trust by cause."""

import json
import sys
from itertools import product

import numpy as np
import rtm_carry_online_current_pool_response_shrink as study
import torch

limits, read, old = study.bounds, study.read, study.old
prev = study.prev
METHODS = study.METHODS
KINDS = ("none", "single", "pooled", "separate")


def solve(gram, rhs):
    """Minimize x'Gx - 2r'x on a small cube, checking all active faces."""
    n = len(rhs)
    assert (
        gram.shape == (n, n)
        and 1 <= n <= 3
        and np.isfinite(gram).all()
        and np.isfinite(rhs).all()
    )
    scale = max(float(np.max(abs(gram))), float(np.max(abs(rhs))), 1e-18)
    g = (gram + gram.T) / (2 * scale)
    r = rhs / scale
    assert np.linalg.eigvalsh(g).min() > -1e-10
    choices = []
    for face in product((0, 1, -1), repeat=n):
        x = np.array(face, float)
        free = x == -1
        x[free] = 0
        if free.any():
            z = np.linalg.lstsq(g[np.ix_(free, free)], (r - g @ x)[free], rcond=None)[0]
            if z.min() < -1e-10 or z.max() > 1 + 1e-10:
                continue
            x[free] = z.clip(0, 1)
        choices.append((float(x @ (g @ x - 2 * r)), x))
    loss, x = min(choices, key=lambda p: p[0])
    err = float(abs(x - np.clip(x - g @ x + r, 0, 1)).max())
    assert err < 1e-8 and loss <= 1e-12
    return x, loss * scale, err


def learn(gram, rhs):
    matrices = [
        np.ones((3, 1)),
        np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
        np.eye(3),
    ]
    w = [np.zeros(3)]
    losses = [0.0]
    err = []
    for a in matrices:
        coeff, value, gap = solve(a.T @ gram @ a, a.T @ rhs)
        w.append(a @ coeff)
        losses.append(value)
        err.append(gap)
    assert max(np.diff(losses)) < 1e-10
    return np.stack(w), losses, max(err)


def causes(x, steps):
    # R2151 observable relation columns 2 and 3 are ongoing rule and sensor probabilities.
    status = x[..., 1, 2:4]
    assert status.min() >= -1e-12 and status.sum(-1).max() <= 1 + 1e-12
    t = np.arange(64)
    counts = (steps[:, :, None] <= t).sum(1)
    last = np.take_along_axis(status, (counts - 1).clip(0)[:, None, :, None], axis=2)
    last = np.where(counts[:, None, :, None] > 0, last, 0.0)
    weights = np.concatenate((1 - last.sum(-1, keepdims=True), last), axis=-1)
    np.testing.assert_allclose(weights.sum(-1), 1.0, rtol=0, atol=1e-12)
    return weights


def fold(n, lock, ids, methods, scalar, idx):
    pred, _ = prev.prev.forecasts(n, methods, scalar, idx)
    values, _ = prev.policy.policy(n, pred)
    d, stops, pair, live, _, _ = read.load(n)
    with np.load(
        old.data.TRIALS[n].frozen.data.PATH
        if n not in (2397, 2465)
        else old.data.TRIALS[n].seal.read.data.PATH
    ) as f:
        state = causes(f["x"], f["steps"])
        np.testing.assert_array_equal(f["steps"], d["steps"])
        np.testing.assert_array_equal(f["flips"], d["flips"])
    y, masks = limits.outcomes(n, lock, ids)
    h, p = np.indices((256, 9))
    terms = []
    for t, stop in enumerate(stops):
        row = dict(zip(("gated", *prev.policy.CONTROLS), values[t], strict=True))
        pos = h, p, stop
        eligible = pair[pos][..., 0, 1, 3].astype(bool)[..., None] & live[pos]
        assert not (eligible & (np.arange(64) < d["steps"][h, stop, None] + 2)).any()
        x = state * eligible[..., None]
        count, err = prev.prev.score.trial.prefix.audit(x, d["steps"], d["flips"])
        assert count > 0 and err < 1e-10
        raw = np.stack([row[k] for k in METHODS])
        b = row["none"]
        design = x[None] * (b - raw)[..., None]
        res = y[:, None] - raw
        gram = np.einsum("mhpti,mhptj,p->mij", design, design, old.W, optimize=True)
        rhs = np.einsum("mhpti,mhpt,p->mi", design, res, old.W, optimize=True)
        terms.append((gram, rhs, design, raw, b))
    return terms, masks, d["steps"], d["flips"], y


def held_out(folds, index):
    train = [
        terms for i, (rows, *_) in enumerate(folds) if i != index for terms in rows
    ]
    assert len(train) == 8
    gram = np.sum([r[0] for r in train], 0)
    rhs = np.sum([r[1] for r in train], 0)
    weights, losses, errors = zip(
        *(learn(g, r) for g, r in zip(gram, rhs, strict=True)), strict=True
    )
    weights = np.stack(weights)
    rows, masks, steps, flips, y = folds[index]
    out = []
    for _, _, design, raw, b in rows:
        v = raw[:, None] + np.einsum("mhpti,mki->mkhpt", design, weights)
        assert v.min() >= -1e-11 and v.max() <= 1 + 1e-11
        np.testing.assert_array_equal(v[:, 0], raw)
        count, err = prev.prev.score.trial.prefix.audit(
            v.transpose(2, 3, 4, 0, 1).reshape(256, 9, 64, -1), steps, flips
        )
        assert count > 0 and err < 1e-10
        gain = (b - y[:, None]) ** 2 - (v - y[:, None]) ** 2
        out.append(np.einsum("mkhpt,p->mkht", gain, old.W))
    return (
        np.einsum("smkht,lht->smklh", np.stack(out), masks),
        masks.sum(-1),
        {"weights": weights.tolist(), "lossDelta": losses, "error": max(errors)},
    )


def report(lock):
    path = limits.ROOT / "rtm-autoresearch-2907-shrink.json"
    assert prev.fit.model.sha(path) == lock
    prior = json.loads(path.read_text())
    baseline = limits.ROOT / "rtm-autoresearch-2769-verification.json"
    assert prev.fit.model.sha(baseline) == old.BASELINE
    hashes = json.loads(baseline.read_text())["hashes"]
    methods, scalar, idx, _ = prev.prev.material(prev.skip.LOCK)
    ids = set()
    folds = []
    for i, n in enumerate(read.panels.TRIALS):
        folds.append(fold(n, hashes[i], ids, methods, scalar, idx[i]))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    num, den, fitted = zip(
        *(held_out(folds, i) for i in range(len(folds))), strict=True
    )
    num = np.stack(num)
    den = np.stack(den)
    results = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(old.cohorts.SCHEDULES):
            for r, phase in enumerate(limits.PHASES):
                key = f"{env}/{schedule}/{phase}"
                b = den[:, r, sl].sum(-1)
                a = num[:, t, :, :, r, sl].sum(-1)
                assert b.min() > 0
                mean = a.sum(0) / b.sum()
                row = {}
                for m, name in enumerate(METHODS):
                    assert abs(mean[m, 0] - prior["rows"][key][name]["before"]) < 1e-13
                    row[name] = dict(zip(KINDS, mean[m].tolist(), strict=True))
                results[key] = {
                    "means": row,
                    "byTrial": (a / b[:, None, None]).tolist(),
                }
    return {
        "run": 2919,
        "source": lock,
        "methods": METHODS,
        "kinds": KINDS,
        "ids": len(ids),
        "trials": list(read.panels.TRIALS),
        "folds": fitted,
        "rows": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
