"""R4297–4308. Is a conflict-dependent release better than a constant release?"""

import json

import numpy as np
import rtm_carry_online_budget_reversal_trace as trace
import torch

base = trace.base
study = trace.study
score = trace.score
REFERENCE = study.ROOT / "rtm-autoresearch-4276-reversal-trace.json"
REGISTER = "be34f55a4267eb7e12bead5f6232491de8cd8055"
LOCK = "b033d3e14fec28767698438082ec029f6708e33052f64b0d86817d6ff102ff94"
SEEDS = tuple(range(430801, 430807))
METHODS = ("internal", "direct")
POLICIES = ("original", "global", "cell", "conflict", "fixed", "retrospective")
LABELS = tuple(
    f"{method}-{policy}" for method in METHODS for policy in ("global", "cell", "fixed")
) + ("internal-direct", "interaction")


def fit():
    dual = base.dual
    data, _ = dual.fit.inputs()
    den = np.zeros(4)
    num = np.zeros(4)
    totals = []
    for i in range(5):
        u = data["arrival"][i]
        v = data["nextStep"][i]
        w = data["weight"][i, :, 0]
        with np.load(dual.base.calibration.past.output(i)) as z:
            ab = np.where(np.arange(64) >= u[None, :, None, None], z["cross"][0], 0.0)
        d = ab + 0.8 * (data["second"][i] - ab) - data["first"][i]
        h = trace.conflict(d)
        late = (v > u)[:, None, None] & (np.arange(64) >= v[:, None, None])
        idx = 2 * late + (d > 0)
        mass = w[..., None] * d**2
        den += np.bincount(idx.ravel(), mass.ravel(), minlength=4)
        num += np.bincount(idx.ravel(), (mass * h).ravel(), minlength=4)
        totals.append([mass.sum(), (mass * h).sum()])
    np.testing.assert_allclose(
        [den.sum(), num.sum()], np.sum(totals, 0), rtol=1e-13, atol=1e-13
    )
    common = num.sum() / den.sum()
    cells = np.divide(num, den, out=np.full(4, common), where=den > 0)
    assert 0 <= common <= 1 and (cells >= 0).all() and (cells <= 1).all()
    np.testing.assert_allclose(den @ cells, num.sum(), atol=1e-13, rtol=1e-13)
    return {
        "common": float(common),
        "cells": cells.tolist(),
        "mass": den.tolist(),
        "weighted": num.tolist(),
        "training": np.array(totals).tolist(),
    }


def effects(x):
    # Last axes are policy and method. Each effect is in Brier gain units.
    gap = x[..., 3:4, :] - x[..., [1, 2, 4], :]
    diff = x[..., 3, 0] - x[..., 3, 1]
    return np.concatenate(
        [
            gap[..., 0],
            gap[..., 1],
            diff[..., None],
            (gap[..., 1, 0] - gap[..., 1, 1])[..., None],
        ],
        -1,
    )


def panel_scores(panel, i, t, features, z, table):
    n, p, q, w, y, v, *_ = panel
    num, lock = score.factor.alignment.SOURCES[i]
    source = study.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert study.sha(source) == lock
    with np.load(source) as f:
        steps, flips = f["steps"], f["flips"]
    u = steps[:, 5] + 2
    np.testing.assert_array_equal(v, steps[:, 6])
    a = p[t]
    ab = score.study.cross_predictions(i)[0, t]
    d = ab + 0.8 * (q[t] - ab) - a
    h = trace.conflict(d)
    valid = v > u
    np.testing.assert_array_equal(valid, features[f"{n}_refresh_use"])
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    last = first.copy()
    last[valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    late = valid[:, None, None] & (np.arange(64) >= v[:, None, None])
    idx = np.where(late, last[..., None], first[..., None])
    common = table["common"]
    cell = np.asarray(table["cells"])[2 * late + (d > 0)]
    # The deployable policies are fixed before computing any in-panel projections.
    orig = 1 + z[:, :2, idx, (d < 0).astype(int)]
    gap = (1 - orig) * d
    start = a + orig * d
    pred = np.stack(
        [
            start,
            start + common * gap,
            start + cell * gap,
            start + h * gap,
            np.broadcast_to(a + d, start.shape),
        ],
        1,
    )
    assert pred.min() >= -1e-14 and pred.max() <= 1 + 1e-14
    count, error = trace.prefix.audit(
        np.moveaxis(pred, (0, 1, 2), (-3, -2, -1)), steps, flips
    )
    assert count > 0 and error < 1e-10
    np.testing.assert_allclose(
        pred[:, 3], a + (orig + (1 - orig) * h) * d, atol=1e-15, rtol=0
    )
    labels = y[:, None, :]
    before = (labels - a) ** 2
    gains = before - ((pred - labels) ** 2).mean(0)
    ret = np.zeros_like(gains[0])
    factors = []
    for sl in (slice(0, 128), slice(128, 256)):
        mass = w[t, sl, :, None] * gap[:, :, sl] ** 2
        den = mass.sum((2, 3, 4))
        num = (mass * h[sl]).sum((2, 3, 4))
        c = np.divide(num, den, out=np.full_like(den, common), where=den > 0)
        assert c.min() >= 0 and c.max() <= 1
        factors.append(c.tolist())
        f = c[:, :, None, None, None]
        approx = start[:, :, sl] + f * gap[:, :, sl]
        ret[:, sl] = before[sl] - ((approx - labels[sl]) ** 2).mean(0)
        # Orthogonality and loss decomposition independent of target signs.
        residual = pred[:, 3, :, sl] - approx
        inner = (w[t, sl, :, None] * residual * gap[:, :, sl]).sum((2, 3, 4))
        np.testing.assert_allclose(inner, 0, atol=1e-13, rtol=0)
        exact = (residual * (2 * (labels[sl] - approx) - residual)).mean(0)
        np.testing.assert_allclose(
            exact, gains[3, :, sl] - ret[:, sl], atol=2e-15, rtol=0
        )
    return np.concatenate([gains, ret[None]]), factors, [count, error]


def report():
    assert study.sha(REFERENCE) == LOCK
    ref = json.loads(REFERENCE.read_text())
    features, _, _, z, weights, _ = base.inputs(False)
    assert weights == ref["weights"] and ref["registration"] == trace.REGISTER
    table = fit()
    err = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        err = np.concatenate([err, f["grid"][None, ..., 5, 0]])
    rows = {}
    projections = {}
    points, draws, keys, audit, prefixes = [], [], [], [], []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        w = panel[3]
        blocks = [[], []]
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            g, coef, checked = panel_scores(panel, i, t, features, z, table)
            prefixes.append(checked)
            for j, env in enumerate(("usual", "shifted")):
                tag = f"{n}/{env}/{s}"
                projections[tag] = coef[j]
                sl = slice(128 * j, 128 * (j + 1))
                values = (g[:, :, sl] * w[t, sl, :, None]).sum(-2)
                for part, mask in meta[2].items():
                    key = f"{tag}/{part}"
                    row = values[:, :, mask[sl]].mean(-1)
                    old = np.array(ref["rows"][key]["gains"])
                    audit.append(
                        float(abs(row[[0, 3, 4]] - old[[[0, 1], [7, 8], [2, 2]]]).max())
                    )
                    rows[key] = row.tolist()
                jack = []
                for h in range(sl.start, sl.stop, 32):
                    b = slice(h, h + 32)
                    raw = g[:5, :, b].mean(-1).reshape(10, 32, 9)
                    e = err[i, t, b]
                    x = score.study.joint.group(e, raw, w[t, b]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, raw), atol=2e-14, rtol=0
                    )
                    jack.append(effects(x.reshape(32, 5, 2)))
                pseudo = np.concatenate(jack)
                full = np.array(rows[tag + "/all"])
                audit.append(float(abs(pseudo.mean(0) - effects(full)).max()))
                blocks[j].append(pseudo)
        for j, env in enumerate(("usual", "shifted")):
            data = np.column_stack(blocks[j])
            ns = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            draws.append(ns.reshape(20000, 128) @ data / 128)
            points.extend(data.mean(0))
            keys.extend(
                f"{n}/{env}/{s}/{m}"
                for s in score.factor.seal.SCHEDULES
                for m in LABELS
            )
    assert len(set(keys)) == 96 and len(rows) == 72 and max(audit) < 2e-15
    sample = np.column_stack(draws)
    point = np.array(points)
    se = sample.std(0, ddof=1)
    assert sample.shape == (20000, 96) and (se > 0).all()
    critical = float(np.percentile(abs((sample - point) / se).max(1), 95))
    tests = {}
    for i, k in enumerate(keys):
        tag, key = k.rsplit("/", 1)
        refrow = np.asarray(rows[tag + "/all"])
        assert abs(point[i] - effects(refrow)[LABELS.index(key)]) < 2e-15
        tests[k] = {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": float(point[i] - critical * se[i]),
            "upper": float(point[i] + critical * se[i]),
        }
    guards = np.array([v for k, v in rows.items() if not k.endswith("/all")])
    assert guards.shape == (60, 6, 2)
    losses = (guards < 0).sum(0).tolist()
    summary = {}
    for m in LABELS:
        group = [v for k, v in tests.items() if k.endswith("/" + m)]
        assert len(group) == 12
        summary[m] = [
            sum(v["mean"] > 0 for v in group),
            sum(v["lower"] > 0 for v in group),
            sum(v["upper"] < 0 for v in group),
        ]
    ok = losses[3][0] == 0 and all(summary[LABELS[i]][1] == 12 for i in (0, 1, 2, 6, 7))
    return {
        "run": 4308,
        "registration": REGISTER,
        "policies": POLICIES,
        "methods": METHODS,
        "table": table,
        "projections": projections,
        "source": LOCK,
        "seeds": SEEDS,
        "draws": 20000,
        "critical": critical,
        "tests": tests,
        "rows": rows,
        "summary": summary,
        "losses": losses,
        "pass": ok,
        "maxError": max(audit),
        "prefix": prefixes,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
