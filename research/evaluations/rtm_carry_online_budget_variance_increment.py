"""R5265. Paired request-level diagnostic on the exact forecasts frozen for R5264."""

import argparse
import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_variance_trial as trial
import torch

REG = "1621638fa5e59e626d96139f9813ee98c466f5b9"
f = trial.forecast
s = trial.score
SEEDS = (526501, 526502)
DRAWS = 20000
NAMES = (
    "middleD",
    "middleV",
    "lateD",
    "lateV",
    "internalGain",
    "directGain",
    "difference",
    "meanVsOdds",
    "liveVsOdds",
    "tenGain",
)
TERMS = ("internal", "internalMean", "direct", "directMean", "odds")


def phases(steps):
    due = steps[:, 5] + 2
    after = np.where(steps > due[:, None], steps, 64).min(1)
    k = np.arange(64)
    seen = k >= after[:, None]
    late = (steps[:, 6] > due)[:, None] & (k >= steps[:, 6, None])
    assert not (late & ~seen).any()
    return (seen & ~late)[:, None], late[:, None]


def terms(y, forecasts, middle, late):
    live, mean, direct, dmean, odds = forecasts
    d = live - mean
    assert not np.where(middle | late, 0.0, d).any()
    gradient = 2 * (y - mean) * d
    square = d * d

    def gain(x, z):
        return (y - z) ** 2 - (y - x) ** 2

    internal = gain(live, mean)
    direct_gain = gain(direct, dmean)
    fraction = gain(mean + 0.1 * d, mean)
    result = np.stack(
        [
            np.where(middle, gradient, 0.0),
            np.where(middle, square, 0.0),
            np.where(late, gradient, 0.0),
            np.where(late, square, 0.0),
            internal,
            direct_gain,
            internal - direct_gain,
            gain(mean, odds),
            gain(live, odds),
            fraction,
        ],
        axis=1,
    )
    a, b, c, e = [result[:, k] for k in range(4)]
    error = max(
        abs(internal - (a + c - b - e)).max(),
        abs(fraction - (0.1 * (a + c) - 0.01 * (b + e))).max(),
        abs(internal + result[:, 7] - result[:, 8]).max(),
    )
    assert error < 1e-12
    return result.mean(-1), float(error)


def panel(i, doc, y, record, values):
    prob, _ = f.inputs(i, doc)
    weights = f.coefficients(i)
    middle, late = phases(doc["steps"])
    hashes = []
    peak = 0.0
    sides = []
    for t in range(2):
        stats = np.zeros((3, len(NAMES), 256, 9))
        for step in f.changes(doc, t, prob[t], values, weights):
            forecasts = doc["one"][t] + step
            hashes.append(f.raw.digest(forecasts))
            assert hashes[-1] == record["hashes"][len(hashes) - 1]
            part, error = terms(
                y[:, None],
                (forecasts[:, f.METHODS.index(name)] for name in TERMS),
                middle,
                late,
            )
            stats += part / 5
            peak = max(peak, error)
        pieces = []
        for j in range(0, 256, 32):
            block = slice(j, j + 32)
            e = doc["error"][t, block]
            v = stats[:, :, block].reshape(-1, 32, 9)
            w = doc["prob"][t, block]
            jack = s.score.joint.group(e, v, w).T
            independent = s.score.checks.pairs(e, v)
            peak = max(
                peak,
                float(abs(jack - independent).max()),
                float(abs(jack.mean(0) - (v * w).sum(-1).mean(-1)).max()),
            )
            pieces.append(jack.reshape(32, 3, len(NAMES)))
        sides.append(np.concatenate(pieces))
    assert len(hashes) == 10 and hashes == record["hashes"] and peak < 1e-12
    return np.stack(sides, axis=1).reshape(2, 128, 2, 3, len(NAMES)), peak


def best(d, v):
    assert np.isfinite(d) and np.isfinite(v) and v >= -1e-14
    v = max(0.0, v)
    t = float(np.clip(d / (2 * v), 0.0, 1.0)) if v > 0 else float(d > 0)
    return t, t * (d - v * t)


def bands(series):
    assert series.shape == (4, 2, 128, 2, 3, len(NAMES))
    points = []
    samples = []
    for j, seed in enumerate(SEEDS):
        # One draw per history, shared across schedules, arms and all diagnostics.
        x = series[:, j].reshape(512, -1)
        counts = np.random.default_rng(seed).multinomial(32, [1 / 32] * 32, (DRAWS, 16))
        assert (counts.sum(-1) == 32).all()
        samples.append((counts.reshape(DRAWS, 512) @ x / 512).reshape(DRAWS, 2, 3, -1))
        points.append(x.mean(0).reshape(2, 3, -1))
    point = np.concatenate(points)
    draws = np.concatenate(samples, axis=1)
    point = np.concatenate([point, point.mean(0, keepdims=True)])
    draws = np.concatenate([draws, draws.mean(1, keepdims=True)], axis=1)
    assert draws.shape == (DRAWS, 5, 3, 10)
    se = draws.std(axis=0, ddof=1)
    valid = (se > 0) & (np.ptp(draws, axis=0) > 0)
    student = np.divide(abs(draws - point), se, out=np.zeros_like(draws), where=valid)
    critical = float(np.quantile(student.max((1, 2, 3)), 0.95, method="higher"))
    return point, se, valid, critical


def describe(mu, se, valid, crit):
    hi = mu + crit * se
    lo = mu - crit * se
    curves = [best(mu[i], mu[i + 1]) for i in (0, 2)]
    delta = sum(x[1] for x in curves)
    upper = None
    if valid[[0, 1, 2, 3, 7]].all():
        upper = float(hi[7] + sum(best(hi[i], max(0.0, lo[i + 1]))[1] for i in (0, 2)))
        assert upper >= mu[7] + delta - 1e-14
    return {
        "terms": {
            k: {
                "estimate": float(mu[i]),
                "se": float(se[i]),
                "lo": float(lo[i]) if valid[i] else None,
                "hi": float(hi[i]) if valid[i] else None,
            }
            for i, k in enumerate(NAMES)
        },
        "oracleFractions": [x[0] for x in curves],
        "oracleGain": delta,
        "oracleVsOdds": float(mu[7] + delta),
        "upperVsOdds": upper,
    }


def summarize(series):
    data = np.stack(series)
    point, se, valid, critical = bands(data)
    keys = [f"{env}/{sched}/all" for env in s.ENVS for sched in f.SCHEDULES] + [
        "pooled"
    ]
    results = {
        key: {
            arm: describe(point[j, a], se[j, a], valid[j, a], critical)
            for a, arm in enumerate(f.CANDIDATES)
        }
        for j, key in enumerate(keys)
    }
    return {
        "critical": critical,
        "valid": int(valid.sum()),
        "results": results,
        "order": NAMES,
        "jack": data.tolist(),
    }


def report(archive=False):
    if archive:
        import rtm_carry_online_budget_wait_trial as src
    else:
        src = trial
    path = f.ROOT / (
        "rtm-autoresearch-5124-wait-trial.json"
        if archive
        else "rtm-autoresearch-5264-variance-trial.json"
    )
    reference = json.loads(path.read_text())
    entries, key, docs = src.seal.load()
    assert key == reference["seal"] and len(docs) == 4
    with src.trial_context():
        head, files, labels = src.prior.outcomes(entries, key)
    assert (
        head == reference["publication"]
        and {str(k): v for k, v in files.items()} == reference["sources"]
    )
    records = json.loads(src.seal.SEAL.read_text())["predictions"]
    series = []
    errors = []
    with patch.object(f, "value", src.forecast.value):
        for i, (doc, (y, _)) in enumerate(zip(docs, labels, strict=True)):
            values = src.forecast.duration.verify(i)
            record = f.commitment(i, doc, values) if archive else records[i]
            block, error = panel(i, doc, y, record, values)
            print(i, error, file=sys.stderr, flush=True)
            series.append(block)
            errors.append(error)
    stats = summarize(series)
    if archive:
        old = json.loads(f.WEIGHTS.read_text())
    for k, candidates in stats["results"].items():
        if k == "pooled":
            continue
        for a, (arm, result) in enumerate(candidates.items()):
            if archive:
                row = old["results"][arm]["penalized"]["means"]
                ix = old["keys"].index(f"R5124/{k}")
                l, m, d, b, o = [row[tag][ix] for tag in TERMS]
            else:
                row = reference["means"][k]["means"][a]
                l, m, d, b, o = [row[f.METHODS.index(tag)] for tag in TERMS]
            expected = [l - m, d - b, l - m - d + b, m - o, l - o]
            errors.extend(
                abs(result["terms"][name]["estimate"] - v)
                for name, v in zip(NAMES[4:9], expected, strict=True)
            )
    assert max(errors) < 1e-12
    if archive:
        return {
            "registration": REG,
            "archive": key,
            "maxError": max(errors),
            "terms": len(NAMES) * 15,
            "valid": stats["valid"],
        }
    return {
        "run": 5265,
        "registration": REG,
        "primary": f.pred.sha(path),
        "seal": key,
        "seeds": SEEDS,
        "draws": DRAWS,
        "maxError": max(errors),
        **stats,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--archive", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(report(parser.parse_args().archive), sort_keys=True, allow_nan=False)
    )
