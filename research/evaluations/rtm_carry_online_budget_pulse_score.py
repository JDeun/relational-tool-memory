"""R4230-4244. Is a one-request adjustment more reliable than holding it?"""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_pulse as train
import rtm_carry_online_budget_untied_score as control
import torch

study = control.study
score = study.score
SEEDS = tuple(range(424401, 424407))
NAMES = (
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "relationOff",
    "pulseOff",
    "R4164",
    "untied",
)
CONTROL = study.ROOT / "rtm-autoresearch-4224-untied.json"


def inputs(check):
    features, refs, signals, new, hashes, weights = control.inputs(False)
    baseline = json.loads(CONTROL.read_text())
    assert baseline["weights"] == weights and baseline["sources"] == hashes
    assert baseline["arms"][-1] == "11" and baseline["methods"] == [
        "internal",
        "direct",
        "untied",
    ]
    batch, locks, doc = train.prepare()
    for k in features:
        np.testing.assert_array_equal(features[k], doc[k])
    with np.load(train.dual.fit.base.rank.PATH) as f:
        h = f["h"] / f["scale"]
    key = train.dual.base.batch_key(batch)
    paths = []
    samples = []
    for i, seed in enumerate(train.dual.train.SEEDS):
        if check:
            rng = np.random.default_rng(seed)
            values = rng.normal(size=(6, 6971, 4)) * 0.1
            values[5] = 0
        else:
            path = train.output(seed)
            paths.append(study.sha(path))
            with np.load(path) as z:
                np.testing.assert_array_equal(
                    z["order"].ravel(), np.random.default_rng(seed).permutation(2560)
                )
                assert (
                    int(z["seed"]) == seed
                    and z["ordinary"].tolist() == [6, 0]
                    and z["audit"].max() < 1e-8
                )
                np.testing.assert_array_equal(z["batch"], key)
                np.testing.assert_array_equal(z["training"], locks)
                np.testing.assert_array_equal(z["slots"], train.SLOTS)
                train.verify(z, doc["x"], h)
                values = z["scores"]
        base = values[..., :2]
        delta = (values[..., 2:3] - values[..., 3:4]) / 2
        pair = np.stack([np.tanh(base), np.tanh(base + delta)], 1)
        refs2 = np.stack([np.tanh(base[0]), signals[-1, i, 0], new[-1, i]])
        samples.append(np.concatenate([pair, np.repeat(refs2[:, None], 2, axis=1)]))
    all_signals = np.stack(samples)
    assert all_signals.shape == (5, 9, 2, 6971, 2) and not all_signals[:, 5].any()
    np.testing.assert_array_equal(all_signals[:, 0, 0], all_signals[:, 6, 0])
    return features, refs[-1], baseline, all_signals, paths


def gains(panel, i, t, z, features, table):
    n, p, q, w, y, v, *_ = panel
    run, lock = score.factor.alignment.SOURCES[i]
    source = study.ROOT / f"rtm-autoresearch-{run}-pool-inputs.npz"
    assert study.sha(source) == lock
    with np.load(source) as f:
        u = f["steps"][:, 5] + 2
    ab = score.study.cross_predictions(i)[0, t]
    move = ab + 0.8 * (q[t] - ab) - p[t]
    h, r, k = np.where((move != 0) & (w[t, :, :, None] > 0))
    index = features[f"{n}_initial_index"].reshape(2, 256, 9)[t, h, r].copy()
    valid = features[f"{n}_refresh_use"]
    np.testing.assert_array_equal(valid, v > u)
    late = valid[h] & (k >= v[h])
    after = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    index[late] = after[np.cumsum(valid)[h[late]] - 1, r[late]]
    age = k - np.where(late, v[h], u[h])
    now = k == np.where(late, v[h], u[h])
    assert age.min() >= 0 and np.array_equal(now, age == 0)
    d = move[h, r, k]
    s = z[:, :, (age == 0).astype(int), index, (d < 0).astype(int)]
    b = table[2 * (64 * late + age) + (d > 0)]
    rate = b * (1 - abs(s)) + np.maximum(s, 0)
    assert rate.min() >= 0 and rate.max() <= 1
    e = y[h, k] - p[t, h, r, k]
    raw = (e**2 - (e - rate * d) ** 2).mean(0)
    np.testing.assert_allclose(
        raw, 2 * e * d * rate.mean(0) - d**2 * (rate**2).mean(0), atol=2e-15, rtol=0
    )
    np.testing.assert_array_equal(raw[0, ~now], raw[6, ~now])
    g = np.zeros((9, 256, 9, 64))
    g[:, h, r, k] = raw
    return g


def report(check):
    features, ref, baseline, z, paths = inputs(check)
    assert study.sha(study.old.TABLE) == study.old.TABLE_LOCK
    table = np.array(
        json.loads(study.old.TABLE.read_text())["development"]["direction"]["beta"]
    )
    err = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        err = np.concatenate([err, f["grid"][None, ..., 5, 0]])
    rows = {}
    points, draws, keys, audit = [], [], [], []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        w = panel[3]
        blocks = [[], []]
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            g = gains(panel, i, t, z, features, table)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                values = (g[:, sl] * w[t, sl, :, None]).sum(-2)
                for part, mask in meta[2].items():
                    tag = f"{env}/{s}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    old = ref["trials"][str(n)]["rows"][tag]
                    other = baseline["rows"][f"{n}/{tag}"][-1]
                    audit.append(
                        float(abs(row[[5, 7, 8]] - [old[5], old[0], other[2]]).max())
                    )
                    rows[f"{n}/{tag}"] = row.tolist()
                jack = []
                for h in range(sl.start, sl.stop, 32):
                    b = slice(h, h + 32)
                    diff = (g[:1, b] - g[1:, b]).mean(-1)
                    e = err[i, t, b]
                    x = score.study.joint.group(e, diff, w[t, b]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, diff), atol=2e-14, rtol=0
                    )
                    jack.append(x)
                pseudo = np.concatenate(jack)
                full = np.array(rows[f"{n}/{env}/{s}/all"])
                audit.append(float(abs(pseudo.mean(0) - (full[0] - full[1:])).max()))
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
                for m in NAMES[1:]
            )
    assert len(set(keys)) == 96 and len(rows) == 72 and max(audit) < 2e-15
    sample = np.column_stack(draws)
    point = np.array(points)
    se = sample.std(0, ddof=1)
    assert sample.shape == (20000, 96)
    critical, lower = score.study.joint.simultaneous.simultaneous(point, sample)
    tests = {}
    for i, k in enumerate(keys):
        prefix, m = k.rsplit("/", 1)
        row = rows[prefix + "/all"]
        assert abs(point[i] - (row[0] - row[NAMES.index(m)])) < 2e-15
        tests[k] = {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lower is None else float(lower[i]),
        }
    guards = np.array([v for k, v in rows.items() if not k.endswith("/all")])
    assert guards.shape == (60, 9)
    losses = (guards < 0).sum(0).tolist()
    wins = {
        m: sum(v["mean"] > 0 for k, v in tests.items() if k.endswith("/" + m))
        for m in NAMES[1:]
    }
    positive = sum(v["lower"] is not None and v["lower"] > 0 for v in tests.values())
    return {
        "run": 4244,
        "registration": control.REGISTER,
        "methods": NAMES,
        "weights": paths,
        "control": study.sha(CONTROL),
        "seeds": SEEDS,
        "draws": 20000,
        "critical": critical,
        "tests": tests,
        "rows": rows,
        "wins": wins,
        "losses": losses,
        "positive": positive,
        "pass": positive == 96 and losses[0] == 0,
        "maxError": max(audit),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    check = p.parse_args().check
    if check:
        print("fixture", report(True)["maxError"])
    else:
        print(json.dumps(report(False), indent=2, sort_keys=True, allow_nan=False))
