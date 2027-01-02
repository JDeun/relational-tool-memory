"""VANE compares expected accuracy and call frequency at exact cue reliabilities."""

import json
from fractions import Fraction as F
from functools import lru_cache

if __package__:
    from . import rtm_repair_memodaydory_buoy as buoy
else:
    import rtm_repair_memodaydory_buoy as buoy

RATES = (
    F(1, 2),
    F(5, 8),
    F(3, 4),
    F(7, 8),
    F(9, 10),
    F(37, 40),
    F(19, 20),
    F(39, 40),
    F(1),
)
POLICIES = ("reset", "calibrated", "priced", "conservative", "blind")
N = 16
HALF = F(1, 2)


def _gain(row):
    """Unnormalized gain in hit probability for this report pattern."""
    return max(row[:2]) + max(row[2:]) - max(buoy._prior(row))


@lru_cache(maxsize=4096)
def _policy(delta, assumed, cost, restrict):
    """Integrate fresh reports and the optional noisy call under each true law.

    Restriction bounds the set of reports that allow a call. Predictions
    always follow the policy's own posterior, even when it skips.
    """
    totals = [[F(0), F(0)] for _ in range(2)]
    for rows in zip(*buoy._laws(delta), strict=True):
        pairs = tuple(zip(*rows, strict=True))
        mixed = tuple((1 - assumed) * a + assumed * b for a, b in pairs)
        call = _gain(mixed) > cost * sum(mixed)
        if restrict:
            reset = tuple((a + b) / 2 for a, b in pairs)
            call = call and _gain(reset) > 0
        for result, true in zip(totals, rows, strict=True):
            if call:
                result[1] += sum(true)
                for i in (0, 2):
                    result[0] += true[i + int(mixed[i + 1] > mixed[i])]
            else:
                zero, one = buoy._prior(mixed)
                result[0] += buoy._prior(true)[int(one > zero)]
    return tuple(map(tuple, totals))


def exact(delta, n, r, flipped=False):
    """One signal and true regime, averaging histories, cues and original laws."""
    delta, r = map(buoy._probability, (delta, r))
    if type(n) is not int or n < 0 or type(flipped) is not bool:
        raise ValueError("Invalid old sample count or stress flag")
    totals = {name: {"accuracy": F(0), "calls": F(0)} for name in POLICIES}
    for original in buoy._history(delta, n):
        p = original[1] / sum(original)
        actual = original[::-1] if flipped else original
        for cue_flip in (False, True):
            weight = r if cue_flip == flipped else 1 - r
            if not weight:
                continue
            blind = 1 - p if cue_flip else p
            calibrated = (1 - r) + (2 * r - 1) * blind
            for name, belief, cost, restrict in (
                ("reset", HALF, 0, False),
                ("calibrated", calibrated, 0, False),
                ("priced", calibrated, F(1, 20), False),
                ("conservative", calibrated, 0, True),
                ("blind", blind, 0, True),
            ):
                values = _policy(delta, belief, cost, restrict)
                for mass, (hits, calls) in zip(actual, values, strict=True):
                    totals[name]["accuracy"] += weight * mass * hits
                    totals[name]["calls"] += weight * mass * calls
    if any(
        totals[k]["calls"] > totals["reset"]["calls"] for k in ("conservative", "blind")
    ):
        raise ArithmeticError("Restricted policy exceeded the reset call count")
    return totals


def report():
    """Test strict dominance in both regimes before converting numbers to JSON."""
    rows = []
    joint = {name: [] for name in POLICIES}
    for r in RATES:
        passed = set(POLICIES)
        for flipped in (False, True):
            signals = [exact(delta, N, r, flipped) for delta in buoy.DELTAS]
            scores = {
                name: {
                    metric: sum(s[name][metric] for s in signals) / len(signals)
                    for metric in ("accuracy", "calls")
                }
                for name in POLICIES
            }
            reset = scores["reset"]
            for name, row in scores.items():
                if (
                    row["accuracy"] <= reset["accuracy"]
                    or row["calls"] >= reset["calls"]
                ):
                    passed.discard(name)
            rows.append(
                {
                    "r": float(r),
                    "flipped": int(flipped),
                    "policies": {
                        name: {k: float(v) for k, v in row.items()}
                        for name, row in scores.items()
                    },
                }
            )
        for name in passed:
            joint[name].append(float(r))
    return {"rows": rows, "joint": joint}


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
