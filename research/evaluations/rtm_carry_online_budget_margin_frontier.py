"""R5296. Optimize a continuous repair threshold without seeing evaluation labels."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_calibrated_safety as prior
import torch

from research.runtime.rtm_binding_margin import margin
from research.runtime.rtm_margin_frontier import apply, frontier, select

REG = "ee8dc04c3b0608602c02ac26fb912c32d0837559"
LOCK = "5fffd5fabe373e687af0153b8965fa453cab4fc435b7eff3f74e1999b1df9dbc"
old = prior.old
FIELDS = (
    "strict",
    "old",
    "unconstrained",
    "robust",
    "adaptive",
    "relaxed",
    "constant",
    "falseEdit",
    "recovered",
)
original = old.decisions


def enriched(scores, cut):
    votes = original(scores, cut)
    rows = []
    for i in range(3):
        gap, pick = margin(scores.roll(-i, 0))
        rows.append(torch.stack([gap, pick], dim=1).numpy())
    data = np.stack(rows, axis=1)
    np.testing.assert_array_equal(
        np.where(data[..., 0] > cut, data[..., 1], 0), votes[..., 0]
    )
    return np.concatenate((votes, data), axis=-1)


def records(base, thresh, calibrate):
    with patch.object(old, "decisions", enriched):
        raw = old.records(base, thresh, calibrate)
    plain = {
        k: (w, {m: v[..., :2].astype(np.int8) for m, v in votes.items()}, err)
        for k, (w, votes, err) in raw.items()
    }
    return raw, plain


def policies(cal, m):
    rows = [(w, data[m][..., 2], data[m][..., 3]) for w, data, _ in cal.values()]
    cuts, stats = frontier(rows)
    robust = select(cuts, stats)
    relaxed = select(cuts, stats, False)
    return robust, relaxed


def simulate(sample, schedule, inputs, table, coeff, low, policies):
    idx, route, u, side = sample
    received = np.where(u < np.repeat(schedule, 128), side, 0)
    seen = inputs[idx, route, received]
    rate = prior.bayes.rates(seen[..., :2], table, *coeff[:2])["joint"]
    gap, pick = [seen[..., k].reshape(old.TRIALS, 16, 16) for k in (2, 3)]
    robust, relaxed = policies
    decisions = [
        apply(tab, p, gap, pick)
        for tab, p in [
            (robust, rate),
            (relaxed, rate),
            (robust, np.full_like(rate, 0.01)),
        ]
    ]
    # The received order is hidden from the policy. Use it only to score chosen edits.
    r = received.reshape(old.TRIALS, 16, 16)
    good = r == 0
    restored = [(p + r) % 3 == 0 for p in decisions]
    gains = [x.astype(float) - good for x in restored]
    false = good & ~restored[0]
    recovered = ~good & restored[0]
    np.testing.assert_array_equal(gains[0], recovered.astype(float) - false)
    vals = np.stack([*gains, false, recovered], axis=-1)
    windows = np.stack([vals[:, sl].mean((0, 1, 2)) for sl in prior.WINDOWS.values()])
    legacy = prior.simulate(sample, schedule, inputs[..., :2], table, coeff, low)
    return np.column_stack([legacy[:, [0, 1, 2, 4]], windows])


def decide(pooled):
    out = {}
    for arm in old.ctx.ARMS:
        name = arm + "/internal"
        won = []
        for s, rows in pooled.items():
            v = rows[name][0]
            controls = [
                rows[key][0, 4]
                for key in ["conditional", *(a + "/direct" for a in old.ctx.ARMS)]
            ]
            if v[4] > max(0, *v[:4], *controls) + 1e-12:
                won.append(s)
        safe = bool(pooled["fall"][name][[1, 3], 4].min() >= -1e-12)
        out[arm] = {"wins": won, "safe": safe, "pass": safe and len(won) == 4}
    return out


@torch.no_grad()
def report():
    def read(tag, digest):
        p = old.ctx.ROOT / f"rtm-autoresearch-{tag}.json"
        assert old.transfer.pred.sha(p) == digest
        return json.loads(p.read_text())

    ref = read("5291-calibrated-safety", LOCK)
    bayes = read("5288-delayed-posterior", ref["source"])
    prev = read("5281-proposal-rate", bayes["source"])
    orig = read("5279-binding-margin", prev["source"])
    x, signals, hashes, _ = old.ctx.train_rows()
    assert hashes == orig["training"]
    assert old.transfer.pred.sha(old.ctx.run.PATH) == orig["calibration"]
    assert old.transfer.pred.sha(old.transfer.QWEN) == orig["reads"]
    base = old.ctx.fit(x, signals, True)
    full, cal = records(base, orig["thresholds"], True)
    models = list(next(iter(cal.values()))[1])
    rules = {m: policies(full, m) for m in models}
    coeff = {m: old.stats(cal, m) for m in models}
    lows = {m: prior.safety(cal, m) for m in models}
    tables = {m: prior.bayes.calibrate(cal, m, coeff[m]) for m in models}
    assert {str(m): v.tolist() for m, v in tables.items()} == bayes["tables"]
    test, _ = records(base, orig["thresholds"], False)
    results = {}
    names = sorted({m[0] for m in models})
    for key, (_, data, err) in test.items():
        sample = old.draw(err, old.SEEDS[0 if key.startswith("usual/") else 1])
        results[key] = {}
        for s, schedule in old.SCENARIOS.items():
            trial = {
                m: simulate(
                    sample, schedule, data[m], tables[m], coeff[m], lows[m], rules[m]
                )
                for m in models
            }
            results[key][s] = {
                n: np.mean([v for m, v in trial.items() if m[0] == n], axis=0)
                for n in names
            }
    pooled = {
        s: {n: np.mean([r[s][n] for r in results.values()], axis=0) for n in names}
        for s in old.SCENARIOS
    }
    results["pooled"] = pooled
    err = max(
        float(
            abs(
                v[:, :4] - np.array(ref["results"][key][s][name])[:, [0, 1, 2, 4]]
            ).max()
        )
        for key, group in results.items()
        for s, row in group.items()
        for name, v in row.items()
    )
    assert err < 1e-12
    return {
        "run": 5296,
        "source": LOCK,
        "registration": REG,
        "exploratory": True,
        "metrics": FIELDS,
        "seeds": old.SEEDS,
        "draws": old.TRIALS,
        "windows": list(prior.WINDOWS),
        "maxError": err,
        "decisions": decide(pooled),
        "thresholds": {
            str(m): [
                [float(t) if np.isfinite(t) else None for t in tab] for tab in pair
            ]
            for m, pair in rules.items()
        },
        "results": {
            k: {s: {n: v.tolist() for n, v in row.items()} for s, row in group.items()}
            for k, group in results.items()
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
