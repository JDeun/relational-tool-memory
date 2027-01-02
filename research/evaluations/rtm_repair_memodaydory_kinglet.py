"""KINGLET. Independent confirmation of the frozen half-gap rule."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_queenfish as q

BASE = 2708001
RATES = (*q.RATES, 8)
CANDIDATE = "threshold_1_2"
COMPARATORS = ("threshold_1_4", "every_16")


def schedule():
    groups = [
        tuple(range(BASE + i * q.N, BASE + (i + 1) * q.N)) for i in range(len(RATES))
    ]
    if len({s for group in groups for s in group}) != len(RATES) * q.N:
        raise ValueError("seed collision")
    return groups


def paired(answers, truth):
    reference = answers[CANDIDATE]
    result = {}
    for name, row in answers.items():
        fixed = lost = 0
        for a, b, t in zip(reference, row, truth, strict=True):
            fixed += int(a == t and b != t)
            lost += int(a != t and b == t)
        result[name] = {"fixed_vs_arm": fixed, "lost_vs_arm": lost}
    return result


def run(events):
    # Match QUEENFISH's timeline, including the boundary report in its
    # preceding block. Change only the reference for paired accounting.
    source = iter(events)
    truth = []
    picks = {name: [] for name in q.ARMS}
    held = dict.fromkeys(q.ARMS, 0)
    calls = {name: [0] * len(q.CAPS) for name in q.ARMS}
    weights = (1, 1, 1)
    for received in range(1, q.LENGTH + 1):
        for name in q.ARMS:
            picks[name].append(held[name])
        target, report = next(source)
        truth.append(target)
        weights = q.update(weights, report)
        mode = max(q.TYPES, key=weights.__getitem__)
        slot = q.block(received)
        for name in q.ARMS:
            if q.request(name, held[name], weights, mode, received, calls[name][slot]):
                held[name] = mode
                calls[name][slot] += 1
    changes = paired(picks, truth)
    result = {}
    for name in q.ARMS:
        entry = q.score(truth, picks[name], calls[name])
        if name in q.THRESHOLDS:
            if entry["calls"] != entry["changed"] or any(
                count > limit for count, limit in zip(calls[name], q.CAPS, strict=True)
            ):
                raise ArithmeticError("threshold budget or refresh")
        elif entry["calls"] != (q.LENGTH - 1) // q.PERIODS[name]:
            raise ArithmeticError("periodic schedule")
        result[name] = {**entry, **changes[name]}
    if tuple(calls["every_16"]) != q.CAPS:
        raise ArithmeticError("periodic reference budget")
    return result


def verdict(arms, stream_budget_ok):
    checks = {
        name: {
            "higher_hits": arms[name]["gap"] > 0,
            "higher_loo": arms[name]["loo_min"] > 0,
        }
        for name in COMPARATORS
    }
    calls_ok = arms[CANDIDATE]["calls"] <= arms["every_16"]["calls"]
    passed = (
        calls_ok
        and stream_budget_ok
        and all(all(row.values()) for row in checks.values())
    )
    return {
        "comparisons": checks,
        "calls_ok": calls_ok,
        "per_stream_calls_ok": stream_budget_ok,
        "passed": passed,
    }


def scenario(rate, seeds):
    rows = [run(q.stream(seed, rate)) for seed in seeds]
    arms = {}
    for name in q.ARMS:
        counts = {k: sum(r[name][k] for r in rows) for k in rows[0][name]}
        scores = [r[name]["hits"] for r in rows]
        gaps = [r[CANDIDATE]["hits"] - r[name]["hits"] for r in rows]
        if sum(gaps) != counts["fixed_vs_arm"] - counts["lost_vs_arm"]:
            raise ArithmeticError("paired accounting")
        arms[name] = {**counts, **q.gap_summary(gaps), "per_stream_hits": scores}
    within_budget = all(r[CANDIDATE]["calls"] <= r["every_16"]["calls"] for r in rows)
    return {
        "seeds": seeds,
        "tools": len(rows) * q.LENGTH,
        "arms": arms,
        **verdict(arms, within_budget),
    }


def study():
    by_change = {
        str(Q(rate, 64)): scenario(rate, seeds)
        for rate, seeds in zip(RATES, schedule(), strict=True)
    }
    return {
        "candidate": CANDIDATE,
        "by_change": by_change,
        "passed": all(row["passed"] for row in by_change.values()),
        "rate_order": list(by_change),
        "filter_change": "1/16",
        "block_caps": q.CAPS,
        "reports_per_stream": q.LENGTH,
        "note": "The 1/8 group follows the original four rates. Positive gaps and paired fixes favor the frozen half-gap candidate. Each condition must beat threshold 1/4 and period 16 in hits and after every single-stream exclusion. Calls are compared with period 16. Call counts do not measure latency or memory.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
