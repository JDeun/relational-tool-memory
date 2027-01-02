"""R8903. Count possible policy assignments and independently replay trust."""

from math import fsum

import numpy as np
import rtm_repair_memodayridgegate_data as ridge
import rtm_repair_memodayvalve_data as valve
import rtm_repair_memodayvalvebound_data as data
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayridgegate_verify import compare, groups
from rtm_repair_memodayserve_verify import _percentile

eq = np.testing.assert_array_equal
P = np.arange(64)
CONTROLS = [2, 0, 6, 4]


def bounds(correct, incorrect):
    """Keep min, max, sum and count at each number of true sources.

    An existing assignment branches into either source for the next policy.
    Python integers keep sums across all assignments exact, even beyond int64.
    """
    if len(correct) != len(incorrect):
        raise ValueError("Mismatched policy counts")
    states = [(0, 0, 0, 1)]
    for c, w in zip(correct, incorrect, strict=True):
        next_states = []
        for k in range(len(states) + 1):
            branches = []
            if k < len(states):
                branches.append((states[k], int(w)))
            if k:
                branches.append((states[k - 1], int(c)))
            next_states.append(
                (
                    min(s[0] + v for s, v in branches),
                    max(s[1] + v for s, v in branches),
                    sum(s[2] + v * s[3] for s, v in branches),
                    sum(s[3] for s, _ in branches),
                )
            )
        states = next_states
    return (
        np.array([s[0] for s in states], dtype=np.int64),
        np.array([s[1] for s in states], dtype=np.int64),
        np.array([s[2] / s[3] for s in states]),
    )


def onset(curves):
    """First count sustaining at least one extra correct answer to the end."""
    return np.array(
        [
            1 + max((k for k, value in enumerate(row) if value < 1), default=-1)
            for row in curves
        ],
        dtype=np.int64,
    )


def allocation(obs, weight, lock):
    _check(weight, (3,), "weight")
    if ((weight < 0) | (weight > 1)).any():
        raise ValueError("Invalid prior probabilities")
    confidence = weight[groups(obs)]
    mask = confidence >= 2 / 3
    eq(lock["confidence"], confidence, err_msg="confidence")
    eq(lock["apply"], mask.astype(np.int64), strict=True, err_msg="apply")
    eq(lock["uniform"], mask.sum() / 64, err_msg="uniform")
    return mask


def _paired(net):
    """Differences are counts per policy, paired over both languages."""
    family = net.reshape(len(net), 32, 2).sum(-1)
    draws = np.random.default_rng(890101).integers(32, size=(4096, 32))
    counts = np.stack([np.bincount(row, minlength=32) for row in draws])
    boot = np.sort(family @ counts.T, axis=1) / 256
    ci = np.array([[_percentile(row, q) for q in (0.025, 0.975)] for row in boot])
    return family.sum(1) / 256, ci


def _routes(mask, per_policy):
    """Mix the two observed paths once per policy, keeping four requests intact."""
    filtered, plain = per_policy
    k = int(mask.sum())
    return np.stack(
        (
            np.where(mask, filtered, plain),
            (k * filtered + (64 - k) * plain) / 64,
            filtered,
            plain,
        )
    )


def audit(mask, pred, choice, truth, raw):
    _check(pred, (64, 10, 2, 4), "pred", codes=2)
    _check(choice, (64,), "choice", codes=2)
    _check(truth["source"], (64,), "source", codes=2)
    _check(truth["target"], (64, 4), "target", codes=2)
    eq(truth["target"], truth["truth"][P, :, truth["source"]])
    _check(raw["timedPred"], (5, 64, 4), "timedPred", codes=2)
    _check(raw["wallMs"], (5, 64, 4), "wallMs")
    if (raw["wallMs"] <= 0).any():
        raise ValueError("Invalid elapsed time")
    target = truth["target"]

    def diffs(bit):
        count = (pred[P, :, bit] == target[:, None]).sum(2)
        return (count[:, 5, None] - count[:, CONTROLS]).T

    source = truth["source"]
    yes, opposite = diffs(source), diffs(1 - source)
    curves = [bounds(c, w) for c, w in zip(yes, opposite, strict=True)]
    minimum, maximum, expected = (
        np.stack(parts) for parts in zip(*curves, strict=True)
    )
    actual = diffs(choice).sum(1)
    k = np.count_nonzero(choice == source)
    if ((actual < minimum[:, k]) | (actual > maximum[:, k])).any():
        raise ValueError("Observed difference outside attainable range")
    sensitivity = (3 * yes + opposite) / 4
    eq(sensitivity.sum(1), expected[:, 48])
    baseline = pred[P, :, choice].transpose(1, 0, 2)[[5, 2]]
    timed = raw["timedPred"][[2, 1]]
    gains = _routes(mask, (baseline == target).sum(2))
    delta, ci = _paired(np.vstack((sensitivity, gains[0] - gains[1:])))
    hits = gains.sum(1)
    measured = _routes(mask, (timed == target).sum(2)).sum(1)
    spent = _routes(mask, raw["wallMs"][[2, 1]].sum(2, dtype=np.float64))
    ms = np.array([fsum(row) for row in spent])
    return {
        "minimum": minimum,
        "maximum": maximum,
        "expected": expected,
        "actual": actual,
        "expectedK": onset(expected),
        "worstK": onset(minimum),
        "delta": delta[:4],
        "ci": ci[:4],
        "passed": (expected[:, 48] >= 6) & (ci[:4, 0] > 0),
        "strong": (minimum[:, 48:] >= 1).all(1),
        "hits": hits,
        "timedHits": measured,
        "wallMs": ms,
        "goodput": 1000 * measured / ms,
        "drift": (timed != baseline).sum((1, 2)),
        "adaptiveDelta": delta[4:],
        "adaptiveCI": ci[4:],
        "adaptivePass": (hits[0] >= hits[1:] + 4).all() and (ci[4:, 0] > 0).all(),
    }


def report():
    lock = data.read(8901)
    mask = allocation(valve.read(8894), ridge.read(8880)["weight"], lock)
    choice = valve.read(8895)["choice"]
    pred = valve.read(8898)["pred"]
    truth = valve.labels()
    rows = [audit(mask, pred[i], choice, truth, valve.read(8896 + i)) for i in (0, 1)]
    checks = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    checks["correctSources"] = np.asarray((choice == truth["source"]).sum())
    compare(data.read(8902), checks)
    return {
        "run": 8903,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8880, *range(8894, 8899), 8901, 8902)],
        "layout": "Exact min, max and integer totals by number of correct source assignments. Trust and estimated serving replay retain the original filter quota.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: checks[k] for k in ("passed", "strong", "adaptivePass")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8903, "verify"), *report())
