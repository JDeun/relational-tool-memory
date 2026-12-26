"""R5288. Only use earlier cohorts to choose between three binding rules."""

import json
import sys

import numpy as np
import rtm_carry_online_budget_proposal_rate as old
import torch

from research.runtime.rtm_delayed_posterior import RATES, posterior

REG = "890556c7be482d5b82f36a622555e483a0f45d90"
LOCK = "5e6e2d9494cb34033505af85ac3e490f39b71c4a787172b6caee91d00b400e68"
FILTERS = ("joint", "persistent", "binary", "rolling")


def category(v):
    return (v[..., 0] != 0).astype(np.int8) * 2 + (v[..., 1] != 0).astype(np.int8)


def calibrate(data, model, previous):
    rows = []
    for w, votes, _ in data.values():
        labels = category(votes[model])
        mass = np.stack(
            [((labels == i) * w[..., None]).sum((0, 1)) / w.sum() for i in range(4)],
            axis=1,
        )
        rows.append(np.stack([mass[0], mass[1:].mean(0)]))
    t = np.mean(rows, axis=0)
    np.testing.assert_allclose(t[:, [1, 3]].sum(1), previous[:2], atol=1e-12, rtol=0)
    return t


def rates(proposed, table, a, b):
    x = category(proposed).reshape(old.TRIALS, 16, 16)
    counts = np.stack([(x == j).sum(-1) for j in range(4)], axis=-1)
    coarsened = counts[..., :2] + counts[..., 2:]
    binary = table[:, :2] + table[:, 2:]
    return {
        "joint": posterior(counts, table) @ RATES,
        "persistent": posterior(counts, table, 0) @ RATES,
        "binary": posterior(coarsened, binary) @ RATES,
        "rolling": old.estimate(coarsened[..., 1] / 16, a, b),
    }


def simulate(votes, sample, calibration, table, schedule):
    a, b, perf = calibration
    idx, route, uniform, side = sample
    actual = np.repeat(schedule, 8)
    received = np.where(uniform < np.repeat(actual, 16), side, 0)
    proposed = votes[idx, route, received]
    predictions = rates(proposed, table, a, b)
    correct = (proposed + received[..., None]) % 3 == 0
    raw = correct.astype(float) - (received == 0)[..., None]
    fixed = raw.reshape(old.TRIALS, 16, 16, 2).mean(2)
    gain = np.concatenate([np.zeros_like(fixed[..., :1]), fixed], axis=-1)
    oracle = np.take_along_axis(gain, old.select(actual, perf)[None, :, None], axis=-1)[
        ..., 0
    ]
    scores = {}
    for name, estimate in predictions.items():
        action = old.select(estimate, perf)
        chosen = np.take_along_axis(gain, action[..., None], axis=-1)[..., 0]
        values = np.stack(
            [
                abs(estimate - actual),
                action == 0,
                action == 1,
                action == 2,
                chosen,
                chosen - fixed[..., 0],
                chosen - fixed[..., 1],
                chosen - oracle,
            ],
            axis=-1,
        )
        scores[name] = np.stack(
            [values[:, sl].mean((0, 1)) for sl in old.WINDOWS.values()]
        )
    return scores


def assess(pooled):
    decisions = {}
    for arm in old.ctx.ARMS:
        name = arm + "/internal"
        wins = []
        for scenario, rows in pooled.items():
            joint = rows["joint"]
            record = joint[name][0]
            best = max(
                rows["rolling"][name][0, 4],
                joint[arm + "/direct"][0, 4],
                joint["conditional"][0, 4],
            )
            if min(record[4:7]) > 1e-12 and record[4] > best + 1e-12:
                wins.append(scenario)
        safe = pooled["fall"]["joint"][name][1, 4] >= -1e-12
        decisions[arm] = {
            "wins": wins,
            "fallSafe": bool(safe),
            "pass": bool(safe and len(wins) == 4),
        }
    return decisions


@torch.no_grad()
def report():
    path = old.ctx.ROOT / "rtm-autoresearch-5281-proposal-rate.json"
    assert old.transfer.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    x, signals, hashes, _ = old.ctx.train_rows()
    base = old.ctx.fit(x, signals, True)
    cuts, _, _ = old.margin.thresholds(base)
    original = old.ctx.ROOT / "rtm-autoresearch-5279-binding-margin.json"
    assert old.transfer.pred.sha(original) == ref["source"]
    info = json.loads(original.read_text())
    assert hashes == info["training"] and cuts == info["thresholds"]
    assert old.transfer.pred.sha(old.ctx.run.PATH) == info["calibration"]
    assert old.transfer.pred.sha(old.transfer.QWEN) == info["reads"]
    cal = old.records(base, cuts, True)
    test = old.records(base, cuts, False)
    models = list(next(iter(test.values()))[1])
    assert len(models) == 21
    coeff = {m: old.stats(cal, m) for m in models}
    assert {str(m): list(v) for m, v in coeff.items()} == ref["calibration"]
    tables = {m: calibrate(cal, m, coeff[m]) for m in models}
    results = {}
    for key, (_, d, err) in test.items():
        sample = old.draw(err, old.SEEDS[0 if key.startswith("usual/") else 1])
        results[key] = {}
        for scenario, schedule in old.SCENARIOS.items():
            scores = {
                m: simulate(d[m], sample, coeff[m], tables[m], schedule) for m in models
            }
            names = sorted({m[0] for m in models})
            results[key][scenario] = {
                z: {
                    name: np.mean(
                        [v[z] for m, v in scores.items() if m[0] == name], axis=0
                    )
                    for name in names
                }
                for z in FILTERS
            }
        print(key, file=sys.stderr, flush=True)
    results["pooled"] = {
        s: {
            z: {
                k: np.mean([v[s][z][k] for v in results.values()], axis=0)
                for k in names
            }
            for z in FILTERS
        }
        for s in old.SCENARIOS
    }
    error = max(
        float(abs(row["rolling"][k] - ref["results"][key][s][k]).max())
        for key, group in results.items()
        for s, row in group.items()
        for k in names
    )
    assert error < 1e-12
    return {
        "run": 5288,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "grid": RATES.tolist(),
        "seeds": old.SEEDS,
        "draws": old.TRIALS,
        "metrics": old.METRICS,
        "windows": list(old.WINDOWS),
        "tables": {str(k): v.tolist() for k, v in tables.items()},
        "maxError": error,
        "results": {
            key: {
                s: {
                    z: {k: v.tolist() for k, v in row.items()}
                    for z, row in group.items()
                }
                for s, group in env.items()
            }
            for key, env in results.items()
        },
        "decisions": assess(results["pooled"]),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
