"""R5291. Transfer a low-prevalence constraint without evaluating future payoffs."""

import json

import numpy as np
import rtm_carry_online_budget_delayed_posterior as bayes
import torch

from research.runtime.rtm_calibrated_safety import mix

REG = "d773c0e7cb55a7ee7f8aaafddbb41b1cba63d7d7"
LOCK = "71f2d05ca8b202adc549688c5f2a86b6c89554176ac89e5d4fc32a7860129656"
old = bayes.old
WINDOWS = {**old.WINDOWS, "first": slice(8, 9)}
NAMES = ("strict", "old", "unconstrained", "pooled", "robust")
FIELDS = (*NAMES, "keepShare", "strictShare", "oldShare")


def safety(calibration, m):
    perf = np.stack(
        [old.stats({key: block}, m)[2] for key, block in calibration.items()]
    )
    low = 0.01 * perf[:, :, 1] - 0.99 * perf[:, :, 0]
    return low


def simulate(sample, schedule, votes, table, coeff, low):
    idx, route, u, side = sample
    actual = np.repeat(schedule, 128)
    received = np.where(u < actual, side, 0)
    proposed = votes[idx, route, received]
    rate = bayes.rates(proposed, table, *coeff[:2])["joint"]
    policy = old.select(rate, coeff[2])
    robust = mix(rate, coeff[2], low)
    pooled = mix(rate, coeff[2], low.mean(0, keepdims=True))
    assert (robust[..., 1:] @ low.T).min() >= -1e-12
    assert (pooled[..., 1:] @ low.mean(0)).min() >= -1e-12
    # No evaluation labels are used above to pick the policy.
    success = (proposed + received[..., None]) % 3 == 0
    gain = success.astype(float) - (received == 0)[..., None]
    payoff = gain.reshape(old.TRIALS, 16, 16, 2).mean(2)
    choices = np.concatenate((np.zeros_like(rate[..., None]), payoff), axis=-1)
    pre = np.take_along_axis(choices, policy[..., None], axis=-1)[..., 0]
    out = np.stack(
        [
            *np.moveaxis(payoff, -1, 0),
            pre,
            (choices * pooled).sum(-1),
            (choices * robust).sum(-1),
            *np.moveaxis(robust, -1, 0),
        ],
        axis=-1,
    )
    return np.stack([out[:, sl].mean((0, 1)) for sl in WINDOWS.values()])


def assess(results):
    out = {}
    for arm in old.ctx.ARMS:
        name = arm + "/internal"
        wins = []
        for s, row in results.items():
            v = row[name][0]
            if (
                v[4]
                > max(0, *v[:3], row[arm + "/direct"][0, 4], row["conditional"][0, 4])
                + 1e-12
            ):
                wins.append(s)
        safe = bool(results["fall"][name][[1, 3], 4].min() >= -1e-12)
        out[arm] = {"wins": wins, "safe": safe, "pass": safe and len(wins) == 4}
    return out


@torch.no_grad()
def report():
    root = old.ctx.ROOT

    def read(tag, digest):
        p = root / f"rtm-autoresearch-{tag}.json"
        assert old.transfer.pred.sha(p) == digest
        return json.loads(p.read_text())

    prior = read("5288-delayed-posterior", LOCK)
    prev = read("5281-proposal-rate", prior["source"])
    orig = read("5279-binding-margin", prev["source"])
    x, signals, hashes, _ = old.ctx.train_rows()
    assert hashes == orig["training"]
    assert old.transfer.pred.sha(old.ctx.run.PATH) == orig["calibration"]
    assert old.transfer.pred.sha(old.transfer.QWEN) == orig["reads"]
    base = old.ctx.fit(x, signals, True)
    calibration = old.records(base, orig["thresholds"], True)
    models = list(next(iter(calibration.values()))[1])
    coeff = {m: old.stats(calibration, m) for m in models}
    assert {str(m): list(v) for m, v in coeff.items()} == prev["calibration"]
    lows = {m: safety(calibration, m) for m in models}
    tables = {m: bayes.calibrate(calibration, m, coeff[m]) for m in models}
    assert {str(m): v.tolist() for m, v in tables.items()} == prior["tables"]
    test = old.records(base, orig["thresholds"], False)
    names = sorted({m[0] for m in models})
    results = {}
    for key, (_, data, err) in test.items():
        sample = old.draw(err, old.SEEDS[0 if key.startswith("usual/") else 1])
        results[key] = {}
        for s, schedule in old.SCENARIOS.items():
            trial = {
                m: simulate(sample, schedule, data[m], tables[m], coeff[m], lows[m])
                for m in models
            }
            results[key][s] = {
                name: np.mean([v for m, v in trial.items() if m[0] == name], axis=0)
                for name in names
            }
    pooled = {
        s: {
            name: np.mean([r[s][name] for r in results.values()], axis=0)
            for name in names
        }
        for s in old.SCENARIOS
    }
    results["pooled"] = pooled
    error = 0.0
    for k, group in results.items():
        for s, row in group.items():
            for name, v in row.items():
                ref = np.asarray(prior["results"][k][s]["joint"][name])
                expected = np.stack(
                    [ref[:, 4] - ref[:, 5], ref[:, 4] - ref[:, 6], ref[:, 4]], axis=-1
                )
                error = max(error, float(np.abs(v[:3, :3] - expected).max()))
    assert error < 1e-12
    return {
        "run": 5291,
        "registration": REG,
        "exploratory": True,
        "source": LOCK,
        "metrics": FIELDS,
        "draws": old.TRIALS,
        "seeds": old.SEEDS,
        "calibrationOrder": list(calibration),
        "lows": {str(k): v.tolist() for k, v in lows.items()},
        "windows": list(WINDOWS),
        "maxError": error,
        "decisions": assess(pooled),
        "results": {
            k: {s: {n: v.tolist() for n, v in row.items()} for s, row in r.items()}
            for k, r in results.items()
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
