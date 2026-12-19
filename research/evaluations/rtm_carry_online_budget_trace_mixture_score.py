"""R4282-4296. Compare conditional trust with the unchanged reader and fixed fallback."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_trace_mixture as train
import torch

trace = train.trace
study = trace.study
score = trace.score
dual = train.dual
SEEDS = tuple(range(429601, 429607))
NAMES = (
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "relationOff",
    "noConflict",
    "R4264",
    "R4276Back",
    "first",
)
CONTROL = study.ROOT / "rtm-autoresearch-4276-reversal-trace.json"


def inputs(check, invalid=False):
    (batch, locks, features), info = train.material()
    key = dual.base.batch_key(batch)
    old_features, _, _, old, weights, _ = trace.base.inputs(False)
    ref = json.loads(CONTROL.read_text())
    assert ref["source"] == study.sha(trace.REFERENCE) and weights == ref["weights"]
    assert ref["registration"] == trace.REGISTER
    for k in features:
        np.testing.assert_array_equal(features[k], old_features[k])
    with np.load(dual.fit.base.rank.PATH) as f:
        h = f["h"] / f["scale"]
    paths = []
    out = []
    for seed in dual.train.SEEDS:
        if check:
            rng = np.random.default_rng(seed)
            # Arbitrary scores indexed by row can separate roundoff-equivalent prefixes.
            if invalid:
                z = rng.normal(scale=0.1, size=(6, 6971, 4))
            else:
                z = features["x"] @ rng.normal(scale=0.1, size=(6, 16, 4))
            z[5] = 0
        else:
            path = train.output(seed)
            paths.append(study.sha(path))
            with np.load(path) as doc:
                assert (
                    int(doc["seed"]) == seed
                    and doc["ordinary"].tolist() == [6, 0]
                    and doc["audit"].max() < 1e-8
                )
                np.testing.assert_array_equal(doc["slots"], train.pulse.SLOTS)
                np.testing.assert_array_equal(doc["training"], locks)
                np.testing.assert_array_equal(doc["batch"], key)
                np.testing.assert_array_equal(
                    doc["order"].ravel(), np.random.default_rng(seed).permutation(2560)
                )
                train.pulse.verify(doc, features["x"], h)
                z = doc["scores"]
        shift = (z[..., 2:3] - z[..., 3:4]) / 2
        raw = np.stack((z[..., :2], z[..., :2] + shift), -1)
        rates = 1 + np.tanh(np.minimum(raw, 0))
        np.testing.assert_allclose(
            rates, train.rates(torch.from_numpy(z)).numpy(), atol=1e-15, rtol=0
        )
        out.append(rates)
    return features, ref, np.stack(out), old[:, 0], paths, info


def gains(panel, i, t, z, features, old):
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
    h = trace.conflict(d)
    valid = v > u
    np.testing.assert_array_equal(valid, features[f"{n}_refresh_use"])
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    last = first.copy()
    last[valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    index = np.where(
        valid[:, None, None] & (np.arange(64) >= v[:, None, None]),
        last[..., None],
        first[..., None],
    )
    side = (d < 0).astype(int)
    base = z[:, :, index, side, 0]
    alt = z[:, :, index, side, 1]
    original = 1 + old[:, index, side]
    mixed = base + h * (alt - base)
    np.testing.assert_allclose(mixed, base * (1 - h) + alt * h, atol=1e-15, rtol=0)
    assert (mixed[:, 5] == 1).all()
    rates = np.concatenate(
        [
            mixed,
            base[:, :1],
            original[:, None],
            original[:, None] * (1 - h),
            np.zeros_like(base[:, :1]),
        ],
        1,
    )
    assert 0 <= rates.min() and rates.max() <= 1
    pred = a + d * rates
    prefix = trace.prefix.audit(np.moveaxis(pred, (0, 1), (-2, -1)), steps, flips)
    assert prefix[0] > 0 and prefix[1] < 1e-10, ("prefix", prefix)
    e = y[:, None, :] - a
    g = e**2 - (y[:, None, :] - pred) ** 2
    np.testing.assert_allclose(
        g, 2 * e * d * rates - (d * rates) ** 2, atol=2e-15, rtol=0
    )
    plus = rates[:, 0] > rates[:, 6]
    minus = rates[:, 0] < rates[:, 6]
    impact = g[:, 0] - g[:, 6]
    assert not impact[~(plus | minus)].any()
    parts = np.stack(
        [impact * plus, impact * minus, plus * (d != 0), minus * (d != 0)]
    ).mean(1)
    return g.mean(0), parts, prefix


def report(check):
    features, ref, z, old_z, paths, info = inputs(check)
    contributions = {}
    prefixes = []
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
            g, impact, check_prefix = gains(panel, i, t, z, features, old_z)
            prefixes.append(check_prefix)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                values = (g[:, sl] * w[t, sl, :, None]).sum(-2)
                impact_mean = (impact[:, sl] * w[t, sl, :, None]).sum(-2)
                for part, mask in meta[2].items():
                    tag = f"{env}/{s}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    old = ref["rows"][f"{n}/{tag}"]["gains"]
                    audit.append(
                        float(
                            abs(row[[5, 7, 8, 9]] - np.array(old)[[2, 0, 4, 3]]).max()
                        )
                    )
                    parts = impact_mean[:, mask[sl]].mean(-1)
                    contributions[f"{n}/{tag}"] = parts.tolist()
                    audit.append(float(abs(parts[0] + parts[1] - row[0] + row[6])))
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
    assert len(set(keys)) == 108 and len(rows) == 72 and max(audit) < 2e-15
    sample = np.column_stack(draws)
    point = np.array(points)
    se = sample.std(0, ddof=1)
    assert sample.shape == (20000, 108)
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
    assert guards.shape == (60, 10)
    losses = (guards < 0).sum(0).tolist()
    wins = {
        m: sum(v["mean"] > 0 for k, v in tests.items() if k.endswith("/" + m))
        for m in NAMES[1:]
    }
    positive = sum(v["lower"] is not None and v["lower"] > 0 for v in tests.values())
    return {
        "run": 4296,
        "registration": train.REGISTER,
        "training": info,
        "contributions": contributions,
        "prefix": prefixes,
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
        "pass": positive == 108 and losses[0] == 0,
        "maxError": max(audit),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    check = p.parse_args().check
    if check:
        features, _, bad, old, _, _ = inputs(True, invalid=True)
        panel = next(iter(score.prior.panels()))
        try:
            gains(panel, 0, 0, bad, features, old)
        except AssertionError as exc:
            assert exc.args and exc.args[0][0] == "prefix", exc
            print("rejected row-index fixture", exc, flush=True)
        else:
            raise AssertionError("negative control passed")
        print("fixture", report(True)["maxError"])
    else:
        print(json.dumps(report(False), indent=2, sort_keys=True, allow_nan=False))
