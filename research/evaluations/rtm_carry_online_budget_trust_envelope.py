"""R4938. Oracle ceilings when only the scalar trust rule may change."""

import json

import numpy as np
import rtm_carry_online_budget_corroboration as study
import torch

REG = "7963b557db759c1cdc2e660cf1a1afb4d570b933"
LOCK = "7a2872b2e189943a20dcf1fa469f6e77bd2f098970bb2fe1351ed3b76531c8e2"
old = study.old
ARMS = (*old.ARMS, "F")
COLS = ("arrival", "corroboration", "perRead", "perRequest", "fullRangeRead")


def gain(cross, square, fraction):
    return fraction * (2 * cross - fraction * square)


def best(cross, square, lower, upper):
    assert (square >= 0).all() and (lower <= upper).all()
    opt = np.divide(cross, square, out=np.zeros_like(cross), where=square > 0)
    return gain(cross, square, np.clip(opt, lower, upper))


def check():
    rng = np.random.default_rng(493801)
    a, b = rng.random((2, 512, 7))
    y = rng.integers(2, size=a.shape)
    d = b - a
    d[:8] = 0
    l, h = np.sort(rng.random((2, len(a))), axis=0)
    l[8:16] = h[8:16]
    mass = ((y - a) * d).sum(-1)
    sq = (d * d).sum(-1)
    opt = best(mass, sq, l, h)
    # Direct loss computation on 1025 fractions. The squared distance to
    # the nearest grid point bounds the remaining error of a quadratic.
    direct = []
    for t in np.linspace(0, 1, 1025):
        pred = a + (l + t * (h - l))[:, None] * d
        direct.append(((a - y) ** 2 - (pred - y) ** 2).sum(-1))
    gap = opt - np.max(direct, axis=0)
    assert gap.min() > -1e-14 and (gap <= sq * ((h - l) / 2048) ** 2 + 1e-14).all()
    return {"cases": len(a), "fractions": len(direct), "maxGap": float(gap.max())}


def analyze(doc, t, prob, y, masks):
    r, _, _, a, live = study.weights(doc, t, prob)
    u, v = doc["steps"][:, 5], doc["steps"][:, 6]
    refresh = (v > u + 2)[:, None, None] & (np.arange(64) >= v[:, None, None])
    parts = (live & ~refresh, refresh)
    starts = (u + 2, v)
    clocks = []
    for phase, first in zip(parts, starts, strict=True):
        fa, fr = [np.take_along_axis(f, first[:, None, None], axis=-1) for f in (a, r)]
        for f, g in ((a, fa), (r, fr)):
            assert not np.where(phase, f - g, 0).any()
        clocks.append((fa, fr))
    name = old.forecast.SCHEDULES[t]
    cs = []
    names = []
    for j, env in enumerate(old.ENVS):
        for phase, mask in masks.items():
            area = mask & ((np.arange(256) // 128) == j)[:, None]
            assert area.any()
            cs.append(area / area.sum())
            names.append(f"{env}/{name}/{phase}")
    cs = np.stack(cs).transpose(1, 2, 0)
    # For each history and path, retain separate optima for each guard.
    w = doc["prob"][t]
    p = doc["one"][t]
    residual = y[:, None] - p
    assert np.isin(y, (0, 1)).all()
    output = np.zeros((len(COLS), len(ARMS), len(names)))
    for seed in range(5):
        raw = study.strict.raw.forecasts(doc, t, seed)
        base = np.concatenate((raw[:, 0], raw[0, 6][None]))
        delta = np.where(live, base - p, 0)
        cross = residual * delta
        square = delta * delta
        for phase, (fa, fr) in zip(parts, clocks, strict=True):
            mask = cs * phase[:, 0, :, None]

            def accumulate(x, mask=mask):
                return (
                    (x.transpose(1, 0, 2, 3).reshape(256, -1, 64) @ mask)
                    .reshape(256, 4, 9, -1)
                    .transpose(1, 0, 2, 3)
                )

            lh = accumulate(cross)
            sq = accumulate(square)
            left = gain(lh, sq, fa)
            right = gain(lh, sq, fr)
            per_read = best(lh, sq, np.minimum(fa, fr), np.maximum(fa, fr))
            per_request = accumulate(
                np.maximum(gain(cross, square, fa), gain(cross, square, fr))
            )
            full = best(lh, sq, np.zeros_like(fa), np.ones_like(fa))
            assert (per_read >= np.maximum(left, right) - 1e-14).all()
            assert (per_request >= per_read - 1e-14).all()
            assert (full >= np.maximum(per_read, 0) - 1e-14).all()
            for i, vals in enumerate((left, right, per_read, per_request, full)):
                output[i] += np.einsum("ahpk,hp->ak", vals, w) / 5
    return {k: output[:, :, i].T.tolist() for i, k in enumerate(names)}


def report():
    root = study.strict.ROOT
    path = root / "rtm-autoresearch-4936-corroboration.json"
    assert study.strict.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    items, key, docs = old.trial.seal.load()
    head, files, labels = old.trial.outcomes(items, key)
    assert old.value.pred.sha(old.value.TRIAL) == old.value.LOCK
    origin = json.loads(old.value.TRIAL.read_text())
    assert key == origin["seal"] and head == origin["publication"]
    assert {str(k): v for k, v in files.items()} == origin["sources"]
    panels = []
    errors = []
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        prob, _ = old.inputs(i, doc)
        rows = {}
        for t in range(2):
            rows.update(analyze(doc, t, prob[t], y, masks))
        assert len(rows) == 24
        for k, row in rows.items():
            saved = np.asarray(ref["panels"][i]["rows"][k]["means"])
            expected = np.vstack((saved[:, [8, 0]], saved[0, [11, 6]]))
            errors.append(float(abs(np.asarray(row)[:, :2] - expected).max()))
        panels.append(rows)
    assert max(errors) < 1e-14
    avg = {k: np.mean([p[k] for p in panels], axis=0) for k in panels[0]}
    decisions = {}
    for j, c in enumerate(ARMS):
        loss = {
            h: [
                k for k, v in avg.items() if not k.endswith("/all") and v[j, i] < -1e-12
            ]
            for i, h in enumerate(COLS)
        }
        missed = [
            k
            for k, v in avg.items()
            if k.endswith("/all") and v[j, 2] < v[3, 0] - 1e-12
        ]
        decisions[c] = {"losses": loss, "belowArrivalF": missed}
    return {
        "registration": REG,
        "source": LOCK,
        "run": 4938,
        "arms": ARMS,
        "columns": COLS,
        "grid": check(),
        "maxError": max(errors),
        "panels": panels,
        "means": {k: x.tolist() for k, x in avg.items()},
        "decisions": decisions,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
