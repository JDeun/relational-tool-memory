"""QUEENFISH. Compare refresh schedules under a shared online filter.

The hidden process starts in equilibrium. The first tool is uniform, and
there is no pre-stream transition to score. An action after the i-th report
can change prediction i+1 only. Calls and observed changes are distinct.
"""

import json
from fractions import Fraction as Q
from itertools import pairwise
from random import Random

TYPES = (0, 1, 2)
PERIODS = {"every_1": 1, "every_4": 4, "every_16": 16, "every_64": 64}
THRESHOLDS = {"threshold_0": 0, "threshold_1_4": 1, "threshold_1_2": 2}
ARMS = (*PERIODS, *THRESHOLDS)
CANDIDATE = "threshold_1_4"
RATES = (0, 1, 4, 16)  # denominator 64
LENGTH = 256
CAPS = (4, 4, 4, 3)
N = 128
BASE = 2704001


def schedule():
    rows = [list(range(BASE + i * N, BASE + (i + 1) * N)) for i in range(len(RATES))]
    if len({s for row in rows for s in row}) != len(RATES) * N:
        raise ValueError("seed collision")
    return rows


def stream(seed, change64):
    """Only a report is exposed to the common filter. Truth is for scoring."""
    rng = Random(seed)
    current = rng.randrange(3)
    for i in range(LENGTH):
        if i and rng.randrange(64) < change64:
            current = (current + 1 + rng.randrange(2)) % 3
        code = rng.randrange(8)
        report = current if code < 6 else (current + code - 5) % 3
        yield current, report


def update(weights, report):
    """Unnormalized integer filter, common denominators 32 and 8 cancel."""
    if report not in TYPES:
        raise ValueError("invalid receipt")
    total = sum(weights)
    return tuple(
        (29 * w + total) * (6 if k == report else 1) for k, w in enumerate(weights)
    )


def block(receipts):
    if not 1 <= receipts <= LENGTH:
        raise ValueError("one-based receipt index")
    return (receipts - 1) // 64


def request(name, held, weights, mode, received, used):
    """The mode and the threshold are computed after the current receipt."""
    if received == LENGTH:
        return False
    if name in PERIODS:
        return received % PERIODS[name] == 0
    difference = weights[mode] - weights[held]
    return (
        used < CAPS[block(received)]
        and difference > 0
        and 4 * difference >= THRESHOLDS[name] * sum(weights)
    )


def segment_counts(truth, hit):
    """Exclude the initial run. A missed run contributes its entire length."""
    changes = missed = delay = immediate = 0
    waiting = False
    for i in range(1, len(truth)):
        if truth[i] != truth[i - 1]:
            missed += int(waiting)
            changes += 1
            waiting = True
            immediate += int(hit[i])
        if waiting:
            if hit[i]:
                waiting = False
            else:
                delay += 1
    return {
        "segments": changes,
        "never_hit": missed + int(waiting),
        "misses_before_first": delay,
        "immediate_hit": immediate,
    }


def score(truth, picks, calls):
    hit = [a == b for a, b in zip(picks, truth, strict=True)]
    changed = fixed = lost = lost_on_report = lost_across_steps = 0
    for i in range(1, len(truth)):
        prev, cur = picks[i - 1], picks[i]
        if prev != cur:
            changed += 1
            # Hold the target fixed to the next tool. Alternative diagnostics
            # rescore on the preceding tool or compare consecutive outcomes.
            fixed += int(prev != truth[i] and cur == truth[i])
            lost += int(prev == truth[i] and cur != truth[i])
            lost_on_report += int(prev == truth[i - 1] and cur != truth[i - 1])
            lost_across_steps += int(hit[i - 1] and not hit[i])
    return {
        "hits": sum(hit),
        "calls": sum(calls),
        "changed": changed,
        "fixed": fixed,
        "lost": lost,
        "lost_on_report": lost_on_report,
        "lost_across_steps": lost_across_steps,
        "all_hit_to_miss": sum(int(a and not b) for a, b in pairwise(hit)),
        **segment_counts(truth, hit),
        **{f"calls_block_{i + 1}": count for i, count in enumerate(calls)},
    }


def run(events):
    truth = []
    picks = {name: [] for name in ARMS}
    calls = {name: [0] * len(CAPS) for name in ARMS}
    held = dict.fromkeys(ARMS, 0)
    weights = (1, 1, 1)
    source = iter(events)
    for received in range(1, LENGTH + 1):
        # Freeze every prediction before asking the shared event source.
        for name in ARMS:
            picks[name].append(held[name])
        actual, report = next(source)
        truth.append(actual)
        weights = update(weights, report)
        mode = max(TYPES, key=weights.__getitem__)
        slot = block(received)
        for name in ARMS:
            used = calls[name][slot]
            if request(name, held[name], weights, mode, received, used):
                calls[name][slot] += 1
                held[name] = mode
    for name, period in PERIODS.items():
        if sum(calls[name]) != (LENGTH - 1) // period:
            raise ArithmeticError("periodic schedule")
    for name in THRESHOLDS:
        if any(x > cap for x, cap in zip(calls[name], CAPS, strict=True)):
            raise ArithmeticError("refresh budget")
    if tuple(calls["every_16"]) != CAPS:
        raise ArithmeticError("block boundaries")
    out = {name: score(truth, picks[name], calls[name]) for name in ARMS}
    for name in ARMS:
        if out[name]["changed"] > out[name]["calls"]:
            raise ArithmeticError("changes without refresh")
        if name in THRESHOLDS and out[name]["calls"] != out[name]["changed"]:
            raise ArithmeticError("threshold refresh without strict gain")
        out[name]["fixed_vs_arm"] = sum(
            pred == t and alt != t
            for t, pred, alt in zip(truth, picks[CANDIDATE], picks[name], strict=True)
        )
        out[name]["lost_vs_arm"] = sum(
            pred != t and alt == t
            for t, pred, alt in zip(truth, picks[CANDIDATE], picks[name], strict=True)
        )
    return out


def gap_summary(delta):
    total = sum(delta)
    return {
        "gap": total,
        "loo_min": total - max(delta),
        "loo_max": total - min(delta),
        "loo_positive": sum(total > x for x in delta),
        "wins": sum(x > 0 for x in delta),
        "ties": delta.count(0),
        "losses": sum(x < 0 for x in delta),
    }


def scenario(rate, seeds):
    rows = [run(stream(s, rate)) for s in seeds]
    result = {}
    for name in ARMS:
        counts = {k: sum(row[name][k] for row in rows) for k in rows[0][name]}
        gaps = [row[CANDIDATE]["hits"] - row[name]["hits"] for row in rows]
        if sum(gaps) != counts["fixed_vs_arm"] - counts["lost_vs_arm"]:
            raise ArithmeticError("paired counts")
        result[name] = {
            **counts,
            **gap_summary(gaps),
            "per_stream_hits": [row[name]["hits"] for row in rows],
        }
    return {"seeds": seeds, "arms": result, "tools": len(rows) * LENGTH}


def study():
    return {
        "by_change": {
            str(Q(rate, 64)): scenario(rate, seeds)
            for rate, seeds in zip(RATES, schedule(), strict=True)
        },
        "filter_change": "1/16",
        "candidate": CANDIDATE,
        "block_caps": CAPS,
        "reports_per_stream": LENGTH,
        "note": "One path per seed. Calls count refreshes, not filter updates or latency. Positive gaps and paired fixes favor candidate. Lost means an actual change made the next prediction wrong when holding the old prediction would have been correct. Lost_on_report compares both predictions on the just-read tool. Lost_across_steps compares consecutive correctness at changed predictions. Switch runs exclude the initial run. Never-hit runs count their full duration in misses_before_first. The four blocks end with receipts 64,128,192,256 and the last receipt cannot trigger a refresh.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
