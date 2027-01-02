"""R4265-4276. Does a reversal of the forecast difference justify falling back?"""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_retreat_score as base
import rtm_carry_online_current_prefix as prefix
import torch

study = base.study
score = base.score
REFERENCE = study.ROOT / "rtm-autoresearch-4264-retreat.json"
REGISTER = "3c34e56995f91ae00fadf4ae75cd888f70235057"
SEEDS = tuple(range(427601, 427607))
NAMES = (
    "internal",
    "direct",
    "fixed",
    "first",
    "back",
    "directBack",
    "fixedBack",
    "forward",
    "directForward",
)
PAIRS = ((4, 0), (5, 1), (6, 2), (7, 0), (8, 1), (4, 5), (4, 6), (4, 7))
LABELS = tuple(NAMES[i] + "-" + NAMES[j] for i, j in PAIRS)
STATS = (
    "mass",
    "conflictMass",
    "active",
    "conflict",
    "internalRetreat",
    "directRetreat",
    "internalDistance",
    "directDistance",
    "internalHelp",
    "directHelp",
    "internalHarm",
    "directHarm",
)


def conflict(d):
    total = np.zeros(d.shape[:-1])
    amount = np.zeros_like(total)
    out = np.empty_like(d)
    for k in range(d.shape[-1]):
        step = d[..., k]
        agreement = np.divide(total, amount, out=np.zeros_like(total), where=amount > 0)
        out[..., k] = np.maximum(-np.sign(step) * agreement, 0.0)
        total += step
        amount += abs(step)
    assert out.min() >= 0 and out.max() <= 1
    return out


def validate(d, h):
    # Independently recompute each prefix without accessing any later request.
    for k in range(d.shape[-1]):
        history = d[..., :k].astype(np.longdouble)
        net = history.sum(-1)
        mass = abs(history).sum(-1)
        expected = np.divide(
            -np.sign(d[..., k]) * net, mass, out=np.zeros_like(net), where=mass > 0
        )
        np.testing.assert_allclose(h[..., k], expected.clip(0), atol=1e-13, rtol=0)
    for k in (1, 16, 32, 63):
        change = d.copy()
        change[..., k:] = -1
        np.testing.assert_array_equal(conflict(change)[..., :k], h[..., :k])


def panel_data(panel, i, t, features, z):
    n, p, q, _, y, v, *_ = panel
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
    time = np.arange(64)
    assert not np.where(time < u[:, None, None], d, 0).any()
    h = conflict(d)
    validate(d, h)
    valid = features[f"{n}_refresh_use"]
    np.testing.assert_array_equal(valid, v > u)
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    last = first.copy()
    last[valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    late = valid[:, None, None] & (time >= v[:, None, None])
    index = np.where(late, last[..., None], first[..., None])
    # A common three-arm array keeps all controls paired for each initialization.
    orig = 1 + z[:, [0, 1, 5]][:, :, index, (d < 0).astype(int)]
    assert orig.shape == (5, 3, 256, 9, 64) and (orig[:, 2] == 1).all()
    rates = np.concatenate(
        [
            orig,
            np.zeros_like(orig[:, :1]),
            orig * (1 - h),
            orig[:, :2] + (1 - orig[:, :2]) * h,
        ],
        axis=1,
    )
    assert rates.min() >= 0 and rates.max() <= 1
    predictions = a + d * rates
    audit = prefix.audit(np.moveaxis(predictions, (0, 1), (-2, -1)), steps, flips)
    assert audit[0] > 0 and audit[1] < 1e-10, audit
    target = y[:, None, :]
    raw = (target - a) ** 2 - (target - predictions) ** 2
    gains = raw.mean(0)
    np.testing.assert_allclose(
        gains,
        2 * (target - a) * d * rates.mean(0) - d**2 * (rates**2).mean(0),
        atol=2e-15,
        rtol=0,
    )
    benefit = raw[:, :2] - raw[:, 2:3]
    distance = ((predictions[:, :2] - predictions[:, 2:3]) ** 2).mean(0)
    negative = (orig[:, :2] < 1) & (d != 0)
    stats = np.concatenate(
        [
            np.stack([d**2, d**2 * (h > 0), d != 0, h > 0]),
            negative.mean(0),
            distance,
            benefit.clip(min=0).mean(0),
            benefit.clip(max=0).mean(0),
        ]
    )
    assert stats.shape == (len(STATS), 256, 9, 64)
    np.testing.assert_allclose(
        stats[8:10] + stats[10:12], gains[:2] - gains[2], atol=2e-15, rtol=0
    )
    return gains, stats, audit


def report(check):
    features, _, _, z, weights, _ = base.inputs(check)
    ref = None
    if not check:
        ref = json.loads(REFERENCE.read_text())
        assert weights == ref["weights"] and ref["registration"] == base.train.REGISTER
    err = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        err = np.concatenate([err, f["grid"][None, ..., 5, 0]])
    rows = {}
    points, draws, keys, audit, prefixes = [], [], [], [], []
    left, right = np.asarray(PAIRS).T
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        w = panel[3]
        blocks = [[], []]
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            g, data, checked = panel_data(panel, i, t, features, z)
            prefixes.append(checked)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                values = (g[:, sl] * w[t, sl, :, None]).sum(-2)
                stat = (data[:, sl] * w[t, sl, :, None]).sum(-2)
                for part, mask in meta[2].items():
                    tag = f"{n}/{env}/{s}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    avg = stat[:, mask[sl]].mean(-1)
                    if ref:
                        expected = np.asarray(ref["rows"][tag])[[0, 1, 5, 6]]
                        audit.append(float(abs(row[:4] - expected).max()))
                    rows[tag] = {"gains": row.tolist(), "stats": avg.tolist()}
                jack = []
                for h in range(sl.start, sl.stop, 32):
                    b = slice(h, h + 32)
                    diff = (g[left, b] - g[right, b]).mean(-1)
                    e = err[i, t, b]
                    x = score.study.joint.group(e, diff, w[t, b]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, diff), atol=2e-14, rtol=0
                    )
                    jack.append(x)
                pseudo = np.concatenate(jack)
                full = np.array(rows[f"{n}/{env}/{s}/all"]["gains"])
                audit.append(
                    float(abs(pseudo.mean(0) - (full[left] - full[right])).max())
                )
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
    assert sample.shape == (20000, 96)
    valid = se > 0
    critical = (
        float(
            np.percentile(abs((sample[:, valid] - point[valid]) / se[valid]).max(1), 95)
        )
        if valid.any()
        else None
    )
    tests = {}
    for i, k in enumerate(keys):
        tag, key = k.rsplit("/", 1)
        row = rows[tag + "/all"]["gains"]
        x, y = PAIRS[LABELS.index(key)]
        assert abs(point[i] - (row[x] - row[y])) < 2e-15
        tests[k] = {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": float(point[i] - critical * se[i]) if valid[i] else None,
            "upper": float(point[i] + critical * se[i]) if valid[i] else None,
        }
    guards = np.array([v["gains"] for k, v in rows.items() if not k.endswith("/all")])
    assert guards.shape == (60, 9)
    losses = (guards < 0).sum(0).tolist()
    summary = {}
    for m in LABELS:
        group = [v for k, v in tests.items() if k.endswith("/" + m)]
        assert len(group) == 12
        summary[m] = [
            sum(v["mean"] > 0 for v in group),
            sum(v["lower"] is not None and v["lower"] > 0 for v in group),
            sum(v["upper"] is not None and v["upper"] < 0 for v in group),
        ]
    ok = losses[4] == 0 and all(summary[LABELS[i]][1] == 12 for i in (0, 5, 6, 7))
    return {
        "run": 4276,
        "registration": REGISTER,
        "methods": NAMES,
        "fields": STATS,
        "weights": weights,
        "source": study.sha(REFERENCE) if ref else None,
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
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    np.testing.assert_allclose(
        conflict(np.array([[0.0, 1.0, 1.0, -1.0, -1.0, -1.0]])),
        [[0.0, 0.0, 0.0, 1.0, 1 / 3, 0.0]],
    )
    check = p.parse_args().check
    if check:
        print("fixture", report(True)["maxError"])
    else:
        print(json.dumps(report(False), indent=2, sort_keys=True, allow_nan=False))
