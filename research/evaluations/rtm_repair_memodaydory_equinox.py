"""EQUINOX. Trust, discard or reverse a previously known cause after a transition."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_polestar as p
from rtm_repair_memodaydory_polestar import t

HAZARDS = tuple(Q(k, 16) for k in (0, 1, 2, 4, 6, 8, 12, 16))
HALF = Q(1, 2)
METHODS = ("trust", "ignore", "hazard", "reverse")


def after(previous, h):
    """Probability of D after a symmetric jump from a known location."""
    if previous not in p.WORLDS or not 0 <= h <= 1:
        raise ValueError("invalid previous cause or transition")
    return h if previous == "upstream" else 1 - h


def plan(up, down, belief):
    # Reports and history have the same law in both worlds. Preserve their
    # joint mass with each possible audit answer until choosing a policy.
    right = belief.numerator
    left = belief.denominator - right
    mixture = tuple(
        tuple(left * x + right * y for x, y in zip(u, d, strict=True))
        for u, d in zip(up, down, strict=True)
    )
    return t.policy(mixture)


def endpoints(rows, denominator):
    """Freeze one policy per belief and score it under both actual locations."""
    beliefs = sorted(set(HAZARDS) | {1 - h for h in HAZARDS})
    totals = {q: ([0] * 4, [0] * 4) for q in beliefs}
    mass = 0
    for pair in rows:
        for reports in p.LIKELIHOOD:
            up, down = p.branches(pair, reports)
            mass += t.pool(up)[0]
            for q, policies in totals.items():
                action = plan(up, down, q)
                for bucket, actual in zip(policies, (up, down), strict=True):
                    for i, v in enumerate(p.play(actual, action)):
                        bucket[i] += v
    if not denominator or mass != p.SCALE * denominator:
        raise ArithmeticError("incomplete report mass")
    return {
        q: tuple(p.metrics(bucket, mass) for bucket in parts)
        for q, parts in totals.items()
    }


def mix(up, down, q):
    return {k: (1 - q) * u + q * down[k] for k, u in up.items()}


def scenario(table, previous, h):
    q = after(previous, h)
    beliefs = (after(previous, 0), HALF, q, after(previous, 1))
    scores = {name: mix(*table[b], q) for name, b in zip(METHODS, beliefs, strict=True)}
    if any(v["net"] > scores["hazard"]["net"] for v in scores.values()):
        raise ArithmeticError("misweighted optimal policy")
    for v in scores.values():
        if v["net"] != v["H"] - t.COST * (1 + v["audit"] + v["checks"]):
            raise ArithmeticError("pricing")
    return scores


def crossing(start, end):
    """Signed differences (trust minus ignore) at h=0 and h=1."""
    if start < 0 or start + end > 0:
        raise ArithmeticError("inconsistent trust advantage")
    # At h=1/2 ignoring is optimal. The difference is affine in true h,
    # so coincident endpoints imply a tie everywhere.
    root = Q(start, start - end) if start != end else None
    return {"at_zero": start, "at_one": end, "net_break_even": root}


def evaluate(rows, denominator):
    table = endpoints(rows, denominator)
    results = []
    gap = {}
    for h in HAZARDS:
        up, down = (scenario(table, previous, h) for previous in p.WORLDS)
        average = {m: mix(up[m], down[m], HALF) for m in METHODS}
        for previous, values in zip(
            (*p.WORLDS, "mean"), (up, down, average), strict=True
        ):
            difference = values["trust"]["net"] - values["ignore"]["net"]
            results.append(
                {
                    "previous": previous,
                    "h": h,
                    **values,
                    "trust_minus_ignore": difference,
                }
            )
            gap[previous, h] = difference
    thresholds = {w: crossing(gap[w, 0], gap[w, 1]) for w in (*p.WORLDS, "mean")}
    for row in results:
        intercept = thresholds[row["previous"]]
        h = row["h"]
        if (
            row["trust_minus_ignore"]
            != (1 - h) * intercept["at_zero"] + h * intercept["at_one"]
        ):
            raise ArithmeticError("non-affine fixed policy")
    return {"rows": results, "crossings": thresholds}


def study():
    bins, joint, _, scale = t.inputs()
    rows = t.data(bins, joint)
    return {
        "study": "EQUINOX",
        "kind": "F",
        "histograms": len(rows),
        "cost": t.COST,
        "assumptions": "The previous cause is known, uniform over U and D. A symmetric switch occurs with probability h. No calibration observations are added.",
        "units": "H is individual accuracy. Net deducts the mandatory report pair, audit and natural checks. The mean equally weights both previous causes.",
        "threshold": "Trust beats ignoring below net_break_even and loses above it. Null means tied throughout.",
        **evaluate(rows, len(bins) * scale ** (t.N + 2)),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
