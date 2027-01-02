"""SAFFRON scores frozen OREGANO policies and checks TURMERIC wiring recovery."""

import json
import sys
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_caraway as caraway
import rtm_repair_memodaydory_mint as mint

DEVICES = range(1765101, 1765109)
REPEATS = (8, 64)
PRIORS = ("1/3", "2/3")
LAYERS = ("layer0", "layer2", "layer4")
BASELINES = ("fit", "unlinked", "blind")


def truth(hw):
    """Decode displayed ABCU, Z0, Z1, Z2, excluding the noisy marker."""
    channels = [hw.target, *(i for i in range(3) if i != hw.target)]
    return {
        "roles": [*hw.a_order, hw.target, *(channels[i] for i in hw.z_order)],
        "signs": list(hw.polarity),
        "port": hw.z_order.index(0),
        "cause": "forward" if hw.forward else "common",
    }


def recovery(fits):
    details = []
    counts = dict.fromkeys(
        ("roles", "signs", "all_roles", "all_signs", "port", "cause", "all"), 0
    )
    for fit in sorted(fits, key=lambda v: v["seed"]):
        seed = fit["seed"]
        actual = truth(mint.wiring(seed))
        estimate = {k: fit[k] for k in actual}
        for k in ("roles", "signs"):
            counts[k] += sum(
                a == b for a, b in zip(actual[k], estimate[k], strict=True)
            )
            counts["all_" + k] += actual[k] == estimate[k]
        for k in ("port", "cause"):
            counts[k] += actual[k] == estimate[k]
        counts["all"] += actual == estimate
        details.append({"device": seed, "truth": actual, "estimate": estimate})
    return {
        "devices": len(details),
        "positions": 7 * len(details),
        "correct": counts,
        "details": details,
    }


def contrast(scores, baseline):
    """Count strict adaptive net wins for pooling. List all baseline wins."""

    def gap(policies):
        return (
            policies["pooled"]["adaptive"]["net"]
            - policies[baseline]["adaptive"]["net"]
        )

    wins = ties = 0
    losses = []
    for row in scores["conditions"]:
        delta = gap(row["policies"])
        if delta < 0:
            losses.append(
                {"device": row["device"], "q": row["q"], "pooled_minus_baseline": delta}
            )
        elif delta > 0:
            wins += 1
        else:
            ties += 1
    return {
        "pooled_minus_baseline": gap(scores["aggregate"]),
        "wins": wins,
        "ties": ties,
        "losses": len(losses),
        "counterexamples": losses,
    }


def evaluate(fits, records):
    for row in records:
        policies = row["policies"]
        for layer in LAYERS:
            if policies[layer] != policies["pooled"]:
                raise AssertionError(
                    f"Decision mismatch at {row['device']}, q={row['q']}, {layer}"
                )
    scores = caraway.evaluate(records)
    aggregate = scores["aggregate"]
    for layer in LAYERS:
        if aggregate[layer] != aggregate["pooled"]:
            raise AssertionError(f"Aggregate mismatch at {layer}")
    return {
        **scores,
        "recovery": recovery(fits),
        "comparisons": {name: contrast(scores, name) for name in BASELINES},
        "layer_policies_equal": True,
        "layer_aggregates_equal": True,
    }


def report(turmeric, oregano):
    # Keep the two sample sizes separate. Each uses the same eight devices.
    if sorted((f["repeats"], f["seed"]) for f in turmeric) != list(
        product(REPEATS, DEVICES)
    ):
        raise ValueError("Expected one fit per device and sample size")
    if sorted((r["repeats"], r["device"], r["q"]) for r in oregano) != list(
        product(REPEATS, DEVICES, PRIORS)
    ):
        raise ValueError("Expected one policy per device, sample size and prior")
    results = {
        str(n): evaluate(
            [f for f in turmeric if f["repeats"] == n],
            [r for r in oregano if r["repeats"] == n],
        )
        for n in REPEATS
    }
    small, large = (
        results[str(n)]["comparisons"]["fit"]["pooled_minus_baseline"] for n in REPEATS
    )
    return {
        "by_repeats": results,
        "pooled_beats_fit_at_8": small > 0,
        "signed_advantage_decreases": large < small,
        "absolute_gap_decreases": abs(large) < abs(small),
    }


if __name__ == "__main__":
    estimates = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    decisions = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    print(json.dumps(report(estimates, decisions), default=str, sort_keys=True))
