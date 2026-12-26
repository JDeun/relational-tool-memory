"""BRACE: exact finite-horizon review with clipped evidence and hidden drift.

A = 1 means the original answer would be correct. Each outcome is encoded
as 2*A+Z. A is recovered from feedback after the submitted answer. The
switch, if present, affects the distribution only, never the policy.
"""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import product

ENVIRONMENTS = ((8, 16, 32, 8), (15, 9, 25, 15))
STEP = (-3, 2, 1, -3)
COST = Fraction(1, 50)
CUTS = (13, 21, 29, 37)


def advance(e, a, z, bound):
    updated = e + STEP[2 * a + z]
    if bound is None:
        return updated
    return min(bound, max(-bound, updated))


def replay(events, bound):
    """Reconstruct the policy state from a retained ordered log of reviews."""
    e = 0
    for a, z in events:
        e = advance(e, a, z, bound)
    return e


def _review(policy, t, e, age, k):
    if policy == "periodic":
        return t % 4 == 0
    if policy == "never":
        return False
    if policy != "adaptive":
        raise ValueError("Unknown review policy")
    # age counts unanswered-by-review requests since the last review.
    return e >= 0 or (k is not None and age + 1 >= k)


def _rates(hits, reviews, denominator):
    acc = Fraction(hits, denominator)
    rate = Fraction(reviews, denominator)
    return {"accuracy": acc, "review": rate, "net": acc - COST * rate}


def scenario(length, start, cut, bound, k, policy="adaptive"):
    """Integrate exactly. State is (evidence, review age, post-switch review seen).

    The last flag is an auditor's record, not observable to the controller.
    Counts are in integer units of 64**(-time), including past rewards.
    """
    if length < 1 or start not in (0, 1) or (cut is not None and not 0 < cut < length):
        raise ValueError("Invalid horizon, starting environment or switch")
    if (bound is not None and bound < 1) or (k is not None and k < 1):
        raise ValueError("Invalid controller")
    states = {(0, 0, False): 1}
    denominator = 1
    hits = checks = post_hits = post_checks = 0
    for t in range(length):
        after = cut is not None and t >= cut
        weights = ENVIRONMENTS[start ^ int(after)]
        future = defaultdict(int)
        step_hits = step_checks = 0
        for (e, age, seen), mass in states.items():
            if not _review(policy, t, e, age, k):
                # The outcome is unavailable at action time. No Z is retained.
                step_hits += mass * (weights[2] + weights[3])
                future[e, age + 1, seen] += 64 * mass
                continue
            step_checks += 64 * mass
            for outcome, weight in enumerate(weights):
                a, z = divmod(outcome, 2)
                flip = int(e >= 0 and z == 1)
                correct = a ^ flip
                step_hits += mass * weight * correct
                # Feedback comes after the decision. Undo the action to recover A.
                next_e = advance(e, correct ^ flip, z, bound)
                future[next_e, 0, seen or after] += mass * weight
        denominator *= 64
        if sum(future.values()) != denominator:
            raise ArithmeticError("Probability mass changed")
        if not (0 <= step_hits <= denominator and 0 <= step_checks <= denominator):
            raise ArithmeticError("Invalid one-step reward")
        hits = 64 * hits + step_hits
        checks = 64 * checks + step_checks
        if after:
            post_hits = 64 * post_hits + step_hits
            post_checks = 64 * post_checks + step_checks
        states = future
    result = {"all": _rates(hits, checks, denominator * length)}
    if cut is not None:
        result["post"] = _rates(post_hits, post_checks, denominator * (length - cut))
        missed = sum(mass for (_, _, seen), mass in states.items() if not seen)
        result["post"]["noReviewProbability"] = Fraction(missed, denominator)
    return result


def _mean(rows):
    """Average leaves with equal scenario weights, never pooling later requests."""
    first = rows[0]
    if isinstance(first, dict):
        return {name: _mean([row[name] for row in rows]) for name in first}
    return sum(rows, Fraction(0)) / len(rows)


def train():
    table = {}
    for bound, k in product((4, 8, 16), (2, 4, 8)):
        cases = [
            scenario(40, start, cut, bound, k)["all"]
            for start, cut in product((0, 1), (None, 20))
        ]
        table[bound, k] = _mean(cases)
    chosen = min(table, key=lambda cfg: (-table[cfg]["net"], *cfg))
    return chosen, [
        {"bound": b, "k": k, "metrics": metrics} for (b, k), metrics in table.items()
    ]


def evaluate(bound, k, policy):
    fixed = {}
    directions = {}
    for start in (0, 1):
        fixed[str(start)] = scenario(48, start, None, bound, k, policy)["all"]
        by_cut = {str(cut): scenario(48, start, cut, bound, k, policy) for cut in CUTS}
        directions[f"{start}To{1 - start}"] = {
            "mean": _mean(list(by_cut.values())),
            "byCut": by_cut,
        }
    return {
        "fixed": {"all": _mean(list(fixed.values())), "byStart": fixed},
        "switched": {
            **_mean([d["mean"] for d in directions.values()]),
            "byDirection": directions,
        },
    }


def compare(results):
    gates = {}
    for case in ("fixed", "switched"):
        row = {name: data[case]["all"] for name, data in results.items()}
        chosen = row["selected"]
        tests = {"fewerThanAlways": chosen["review"] < row["always"]["review"]}
        for name in ("permanent", "unbounded", "periodic"):
            tests["higherNetThan" + name.capitalize()] = (
                chosen["net"] > row[name]["net"]
            )
        gates[case] = tests
    gates["joint"] = all(all(checks.values()) for checks in gates.values())
    return gates


def report():
    (bound, k), training = train()
    controls = {
        "selected": (bound, k, "adaptive"),
        "always": (bound, 1, "adaptive"),
        "permanent": (bound, None, "adaptive"),
        "periodic": (bound, 4, "periodic"),
        "never": (bound, None, "never"),
        "unbounded": (None, k, "adaptive"),
    }
    results = {name: evaluate(*params) for name, params in controls.items()}
    return {
        "training": training,
        "selected": {"bound": bound, "k": k},
        "evaluation": results,
        "gates": compare(results),
    }


if __name__ == "__main__":
    print(
        json.dumps(report(), default=float, allow_nan=False, sort_keys=True, indent=2)
    )
