"""FANTAIL. Exact prediction after a true or false correction of one record."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod

MEANS = tuple(Q(n, 4) for n in (-3, -1, 1, 3))
RATES = tuple(Q(n, 4) for n in range(5))
METHODS = ("before", "after", "drop_first", "current_only")


def likelihood(mean, signs):
    return prod(((1 + mean * sign) / 2 for sign in signs), start=Q(1))


@cache
def estimate(rate, past, current):
    """Assume all supplied records are clean. Integrate over both hidden regimes."""
    moment = total = Q(0)
    for mean, flip in product(MEANS, (False, True)):
        prior = rate if flip else 1 - rate
        now = -mean if flip else mean
        w = prior * likelihood(mean, past) * likelihood(now, current)
        moment += now * w
        total += w
    return moment / total


def choice(mean):
    return 1 if mean >= 0 else -1


def change(old, new):
    if new == old:
        return "unchanged"
    if new == -old:
        return "direction"
    if choice(new) == choice(old):
        return "strength"
    return "other"


def toggle(history):
    return (-history[0], *history[1:])


def predictions(rate, record, current):
    edited = toggle(record)
    withdrawn = toggle(edited)
    replayed = toggle(withdrawn)
    before = estimate(rate, record, current)
    after = estimate(rate, edited, current)
    # Replay from the event record instead of looking up the original forecast.
    assert record == withdrawn and edited == replayed
    for history, score in ((withdrawn, before), (replayed, after)):
        rebuilt = estimate.__wrapped__(rate, history, current)
        assert rebuilt == score and choice(rebuilt) == choice(score)
    return (
        before,
        after,
        estimate(rate, record[1:], current),
        estimate(rate, (), current),
    )


def metrics(scores, now):
    """Average over both possible next signs. Gains and losses are vs before."""
    out = {"mass": Q(1), "touch_zero": Q(0 in scores[:2])}
    original = choice(scores[0])
    for key, value in zip(METHODS, scores, strict=True):
        prediction = choice(value)
        hit = (1 + prediction * now) / 2
        out[key + "_hit"] = hit
        out[key + "_fixed"] = hit if prediction != original else Q(0)
        out[key + "_lost"] = 1 - hit if prediction != original else Q(0)
        out[key + "_mse_mean"] = (value - now) ** 2
        out[key + "_mse_sign"] = 1 - 2 * value * now + value**2
    return out


def breakdown(rate, flip, error):
    """Condition on the actual regime and correction quality for scoring only."""
    sums = defaultdict(lambda: defaultdict(Q))
    for signs in product((-1, 1), repeat=5):
        past, current = signs[:3], signs[3:]
        record = toggle(past) if error else past
        scores = predictions(rate, record, current)
        group = change(*scores[:2])
        for mean in MEANS:
            now = -mean if flip else mean
            weight = likelihood(mean, past) * likelihood(now, current) / len(MEANS)
            for key, value in metrics(scores, now).items():
                sums[group][key] += weight * value
                sums["all"][key] += weight * value
    assert sums["all"]["mass"] == 1
    for row in sums.values():
        for key in METHODS:
            assert (
                row[key + "_hit"] - row["before_hit"]
                == row[key + "_fixed"] - row[key + "_lost"]
            )
    return sums


def normalized(rows):
    """Mass is within stratum. Other fields are conditional on the change group."""
    return {
        group: {k: str(v if k == "mass" else v / row["mass"]) for k, v in row.items()}
        for group, row in rows.items()
    }


def study():
    result = {}
    for rate in RATES:
        strata = {}
        overall = defaultdict(lambda: defaultdict(Q))
        for flip, error in product((False, True), repeat=2):
            weight = (rate if flip else 1 - rate) / 2
            if not weight:
                continue
            rows = breakdown(rate, flip, error)
            label = ("reversed" if flip else "stable") + (
                "_true" if error else "_false"
            )
            strata[label] = normalized(rows)
            for group, fields in rows.items():
                for key, value in fields.items():
                    overall[group][key] += weight * value
        assert overall["all"]["mass"] == 1
        for name in ("hit", "mse_mean", "mse_sign"):
            row = overall["all"]
            assert row["before_" + name] == row["after_" + name]
        strata["overall"] = normalized(overall)
        result[str(rate)] = strata
    return {"rates": result, "withdrawal_and_replay_exact": True}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
