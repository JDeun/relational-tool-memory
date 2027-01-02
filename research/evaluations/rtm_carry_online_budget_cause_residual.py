"""R5268. Isolate the sensitivity to cause binding above a strong direct rule."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_cause_repair_score as prior
import torch

from research.runtime.rtm_cause_residual import cause_residual

run, f, archive = prior.run, prior.f, prior.archive
REG = "8902f4be4e274298587000bcd88ca5d863e3852f"
METRICS = (
    "internalVsOdds",
    "directVsOdds",
    "internalVsDirect",
    "internalVsSham",
    "directVsSham",
    "internalVsOriginal",
    "directVsOriginal",
)
SEEDS = (526801, 526802)
ARMS = tuple(f.CANDIDATES[i] for i in prior.MODELS)
ENVS = prior.inc.s.ENVS
DRAWS = 20000


def apply(odds, raw):
    # Order is binding, method, history, allocation path, time.
    assert raw.shape == (3, *odds.shape)
    anchor = torch.from_numpy(odds)
    out = []
    for j in range(3):
        x = np.roll(raw, -j, axis=0)
        val = cause_residual(anchor, *map(torch.from_numpy, x)).numpy()
        ref = np.clip(odds + (x[0] - x.mean(0)), 0, 1)
        np.testing.assert_allclose(val, ref, atol=1e-15, rtol=0)
        out.append(val)
    return np.stack(out)


def contrast(y, one, odds, raw):
    adjusted = apply(odds, raw)
    error = (y - adjusted) ** 2
    gain = (y - one) ** 2 - error[0]
    vs_odds = (y - odds) ** 2 - error[0]
    sham = error[1:].mean(0) - error[0]
    original = (y - raw[0]) ** 2 - error[0]
    difference = error[0, 1] - error[0, 0]
    return gain, np.stack([*vs_odds, difference, *sham, *original])


def proposals(doc, t, prob, values, weights, result, j):
    a = prior.MODELS[j]
    signals = np.concatenate([result[:, j], np.zeros_like(result[:, j, :, :1])], axis=2)
    assert not doc["signals"][a, :, 2].any()
    np.testing.assert_allclose(signals[0], doc["signals"][a, :, :3], atol=1e-8, rtol=0)
    modes = (*run.KINDS, "off")
    coeff = {(b, name): weights[a, name] for b in range(3) for name in modes}
    with (
        patch.object(f, "LEARNED", modes),
        patch.object(f, "METHODS", (*modes, "first", "F", "odds")),
    ):
        for step in f.changes({**doc, "signals": signals}, t, prob, values, coeff):
            one = doc["one"][t]
            raw = step[:, :3] + one
            odds = np.broadcast_to(step[0, -1] + one, raw.shape[1:]).copy()
            assert np.array_equal(raw[0, 2], raw[1, 2]) and np.array_equal(
                raw[0, 2], raw[2, 2]
            )
            off = apply(odds[2], raw[:, 2])
            np.testing.assert_allclose(
                off, np.broadcast_to(odds[2], off.shape), atol=1e-12, rtol=0
            )
            yield odds[:2], raw[:, :2]


def panel(i, doc, labels, values, result):
    y, masks = labels
    prob, _ = f.inputs(i, doc)
    weights = f.coefficients(i)
    guards = {}
    blocks = []
    for t, schedule in enumerate(f.SCHEDULES):
        gain = np.zeros((2, 2, 256, 9, 64))
        series = np.zeros((2, 7, 256, 9))
        for j in range(2):
            for seed, (odds, raw) in enumerate(
                proposals(doc, t, prob[t], values, weights, result, j)
            ):
                val, delta = contrast(y[:, None], doc["one"][t], odds, raw)
                assert delta.shape == (7, 256, 9, 64)
                gain[j] += val / 5
                series[j] += delta.mean(-1) / 5
            assert seed == 4
        weight = doc["prob"][t]
        for e, env in enumerate(ENVS):
            sl = slice(e * 128, (e + 1) * 128)
            scores = (gain[:, :, sl] * weight[sl, :, None]).sum(-2)
            for part, mask in masks.items():
                guards[f"{env}/{schedule}/{part}"] = (
                    scores[:, :, mask[sl]].mean(-1).tolist()
                )
        jack = []
        for h in range(0, 256, 32):
            sl = slice(h, h + 32)
            data = series[:, :, sl].reshape(14, 32, 9)
            e = doc["error"][t, sl]
            s = prior.inc.s.score
            row = s.joint.group(e, data, weight[sl]).T
            np.testing.assert_allclose(row, s.checks.pairs(e, data), atol=2e-14, rtol=0)
            np.testing.assert_allclose(
                row.mean(0), (data * weight[sl]).sum(-1).mean(-1), atol=1e-14, rtol=0
            )
            jack.append(row.reshape(32, 2, 7))
        blocks.append(np.concatenate(jack))
    assert len(guards) == 24
    return guards, np.stack(blocks, axis=1).reshape(2, 128, 2, 2, 7)


def bands(data):
    assert data.shape == (4, 2, 128, 2, 2, 7)
    point = []
    samples = []
    for j, seed in enumerate(SEEDS):
        x = data[:, j].reshape(512, 28)
        counts = np.random.default_rng(seed).multinomial(32, [1 / 32] * 32, (DRAWS, 16))
        samples.append((counts.reshape(DRAWS, 512) @ x / 512).reshape(DRAWS, 2, 2, 7))
        point.append(x.mean(0).reshape(2, 2, 7))
    mu = np.concatenate(point)
    draws = np.concatenate(samples, axis=1)
    mu = np.concatenate([mu, mu.mean(0, keepdims=True)])
    draws = np.concatenate([draws, draws.mean(1, keepdims=True)], axis=1)
    assert draws.shape == (DRAWS, 5, 2, 7)
    se = draws.std(axis=0, ddof=1)
    valid = (se > 0) & (np.ptp(draws, axis=0) > 0)
    z = np.divide(abs(draws - mu), se, out=np.zeros_like(draws), where=valid)
    crit = float(np.quantile(z.max((1, 2, 3)), 0.95, method="higher"))
    return mu, se, valid, crit


def summary(guards, data):
    averages = {k: np.mean([row[k] for row in guards], axis=0) for k in guards[0]}
    keys = [f"{e}/{t}/all" for e in ENVS for t in f.SCHEDULES]
    mu, se, valid, c = bands(data)
    learned = json.loads(f.WEIGHTS.read_text())
    errors = []
    results = {}
    decisions = {}
    for j, arm in enumerate(ARMS):
        losses = np.stack([v[j] for k, v in averages.items() if k not in keys])
        assert losses.shape == (20, 2)
        wins = 0
        for i, key in enumerate([*keys, "pooled"]):
            if i < 4:
                ix = learned["keys"].index("R5124/" + key)
                old = learned["results"][arm]["penalized"]["means"]
                z = averages[key][j]
                errors.extend(abs(mu[i, j, :2] - (z - old["odds"][ix])))
                errors.extend(
                    abs(mu[i, j, 5:] - (z - np.array([old[k][ix] for k in run.KINDS])))
                )
                errors.append(abs(mu[i, j, 2] - (z[0] - z[1])))
                idx = [0, 2, 3, 5]
                wins += int(
                    (valid[i, j, idx] & (mu[i, j, idx] > c * se[i, j, idx])).sum()
                )
            stats = {}
            for k, metric in enumerate(METRICS):
                estimate = mu[i, j, k]
                gap = c * se[i, j, k]
                stats[metric] = {
                    "estimate": float(estimate),
                    "lo": float(estimate - gap) if valid[i, j, k] else None,
                    "hi": float(estimate + gap) if valid[i, j, k] else None,
                }
            results.setdefault(key, {})[arm] = stats
        losses_count = (losses < -1e-14).sum(0).tolist()
        decisions[arm] = {
            "bounds": wins,
            "losses": losses_count,
            "pass": wins == 16 and losses_count[0] == 0,
        }
    assert max(errors) < 1e-12
    return {
        "maxError": float(max(errors)),
        "valid": int(valid.sum()),
        "critical": c,
        "means": {k: v.tolist() for k, v in averages.items()},
        "results": results,
        "decisions": decisions,
    }


def report():
    ref = json.loads((f.ROOT / "rtm-autoresearch-5124-wait-trial.json").read_text())
    entries, key, docs = archive.seal.load()
    assert key == ref["seal"]
    with archive.trial_context():
        head, files, labels = archive.prior.outcomes(entries, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    guards, rows = [], []
    with np.load(run.PATH) as reads, patch.object(f, "value", archive.forecast.value):
        np.testing.assert_array_equal(reads["ordinary"], [6, 0])
        for i, (doc, lab) in enumerate(zip(docs, labels, strict=True)):
            run.check(i, reads)
            values = archive.forecast.duration.verify(i)
            g, r = panel(i, doc, lab, values, reads[f"panel{i}"])
            guards.append(g)
            rows.append(r)
            print(i, file=sys.stderr, flush=True)
    data = np.stack(rows)
    return {
        "run": 5268,
        "registration": REG,
        "reader": f.pred.sha(run.PATH),
        "archive": key,
        "metrics": METRICS,
        "arms": ARMS,
        "seeds": SEEDS,
        "kinds": run.KINDS,
        "draws": DRAWS,
        "panels": guards,
        "jack": data.tolist(),
        **summary(guards, data),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
