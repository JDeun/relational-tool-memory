"""BEACON prices one BUOY call given a free noisy cue about regime reversal.

Policies see the cue and the reports. Only the evaluator knows whether the
regime actually reversed. All mixtures are exact until JSON serialization.
"""

import json
from fractions import Fraction as F

if __package__:
    from . import rtm_repair_memodaydory_buoy as buoy
else:
    import rtm_repair_memodaydory_buoy as buoy

RATES = tuple(F(i, 8) for i in range(4, 9))
POLICIES = ("calibrated", "ignore", "blind")
N = 16
COST = F(1, 20)


def exact(delta, n, cost, r, flipped=False):
    """Score each rule conditional on the actual regime, integrating both cues."""
    delta, cost, r = map(buoy._probability, (delta, cost, r))
    if type(n) is not int or n < 0 or type(flipped) is not bool:
        raise ValueError("Invalid old sample count or stress flag")

    # The fresh structure remains marginally fair in either regime. Reset
    # ignores both history and cue, but still conditions on the fresh reports.
    reset = buoy._average(*buoy._policy(delta, F(1, 2), cost), cost)
    totals = {name: [F(0)] * 3 for name in ("calibrated", "blind")}
    for original in buoy._history(delta, n):
        p = original[1] / sum(original)
        actual = original[::-1] if flipped else original
        # The two regimes have equal prior mass for inference. Conditional
        # on a persistence cue, this is the fresh independent probability.
        calibrated = (1 - r) + (2 * r - 1) * p
        for cue_flip in (False, True):
            weight = r if cue_flip == flipped else 1 - r
            if not weight:
                continue
            for name, belief in (("calibrated", calibrated), ("blind", p)):
                assumed = 1 - belief if cue_flip else belief
                shared, independent = buoy._policy(delta, assumed, cost)
                for j, (a, b) in enumerate(zip(shared, independent, strict=True)):
                    totals[name][j] += weight * (actual[0] * a + actual[1] * b)

    scores = {name: buoy._record(values, cost) for name, values in totals.items()}
    scores["ignore"] = reset
    if r == F(1, 2) and scores["calibrated"] != reset:
        raise ArithmeticError("Uninformative cue changed the calibrated forecast")
    if r == 1 and scores["calibrated"] != scores["blind"]:
        raise ArithmeticError("Perfect cue produced inconsistent forecasts")
    return {name: scores[name] for name in POLICIES}


def report():
    """Keep the two actual regimes and four equally likely signals separate."""
    rows = []
    for r in RATES:
        for signal, delta in enumerate(buoy.DELTAS):
            for flipped in (False, True):
                results = exact(delta, N, COST, r, flipped)
                rows.append(
                    {
                        "r": float(r),
                        "signal": signal,
                        "flipped": int(flipped),
                        "policies": {
                            name: {k: float(x) for k, x in values.items()}
                            for name, values in results.items()
                        },
                    }
                )
    return {"rows": rows}


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
