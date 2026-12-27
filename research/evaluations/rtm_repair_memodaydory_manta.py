"""MANTA. Repair a purchased report and separate prediction from cause identification."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

S = (-1, 1)
SOURCES = ("A", "B")
FEE = Q(1, 32)
ABSTAIN = Q(3, 4)
ACTIONS = {
    "none": (False, ()),
    "fresh_A": (False, ("A",)),
    "fresh_B": (False, ("B",)),
    "force_A": (True, ("A",)),
    "force_B": (True, ("B",)),
    "force_AB": (True, SOURCES),
}


def opposite(source):
    if source not in SOURCES:
        raise ValueError("unknown source")
    return "B" if source == "A" else "A"


def emission(h, y, source, z):
    p = Q(1) if source == h else Q(1, 4)
    return p if z == y else 1 - p


def normalize(weights):
    total = sum(weights.values())
    if not total:
        raise ValueError("impossible transcript")
    return {x: w / total for x, w in weights.items() if w}


def refilter(calibration, paid, report):
    """The paid action stays fixed. The erroneous selection is not another signal."""
    return normalize(
        {
            (h, y): Q(1, 4)
            * (Q(3, 4) if h == calibration else Q(1, 4))
            * emission(h, y, paid, report)
            for h, y in product(SOURCES, S)
        }
    )


def actual_logs():
    # Generate the true calibration, then invert it in transmission. Only the
    # indicated paid report is generated. No other response is part of the log.
    logs = {}
    for h, y, e, z in product(SOURCES, S, SOURCES, S):
        paid = opposite(e)
        weight = Q(1, 4) * Q(3 if h == e else 1, 4) * emission(h, y, paid, z)
        logs.setdefault((paid, z), {})[h, y] = weight
    return logs


def marginal(joint, sign):
    return sum((w for (_, y), w in joint.items() if y == sign), Q())


def decide(joint, abstain=True):
    sign = max(S, key=lambda z: marginal(joint, z))
    if abstain and marginal(joint, sign) <= ABSTAIN:
        return 0
    return sign


def repaired(assumed, paid, z, truth):
    state = refilter(assumed, paid, z)
    answer = decide(state, False)
    return {
        "assumed": assumed,
        "paid": paid,
        "report": z,
        "joint": {
            f"{h}/{y}": str(state.get((h, y), Q())) for h, y in product(SOURCES, S)
        },
        "p_report": str(marginal(state, z)),
        "map": answer,
        "map_belief": str(marginal(state, answer)),
        "map_actual": str(marginal(truth, answer)),
        "with_abstention": decide(state),
    }


def replay(paid, z, truth):
    # Retract the correction, then reapply it. No replacement report is read.
    stages = {
        label: repaired(e, paid, z, truth)
        for label, e in (
            ("delivered", paid),
            ("corrected", opposite(paid)),
            ("withdrawn", paid),
            ("reapplied", opposite(paid)),
        )
    }
    if (
        stages["delivered"] != stages["withdrawn"]
        or stages["corrected"] != stages["reapplied"]
    ):
        raise ArithmeticError("edit not reversible")
    return stages


def possible(state, action):
    """Only the selected intervention is revealed in each decision branch."""
    forced, sources = ACTIONS[action]
    for signs in product(S, repeat=len(sources)):
        weights = {}
        for (h, y), mass in state.items():
            # On the clone the intervened outcome replaces Y, not the held event.
            v = 1 if forced else y
            weights[h, y] = mass * prod(
                (emission(h, v, s, z) for s, z in zip(sources, signs, strict=True)),
                start=Q(1),
            )
        probability = sum(weights.values())
        if probability:
            yield signs, probability, normalize(weights)


def assess(state, action):
    cost = FEE * len(ACTIONS[action][1])
    hits = defer = identified = total = Q()
    map_hits = Q()
    branches = []
    for signs, p, post in possible(state, action):
        total += p
        certain = len({h for h, _ in post}) == 1
        if certain:
            identified += p
        guess = decide(post)
        if guess:
            hits += p * marginal(post, guess)
        else:
            defer += p
        map_hits += p * marginal(post, decide(post, False))
        branches.append(
            {"signals": signs, "p": str(p), "guess": guess, "identified": certain}
        )
    if total != 1:
        raise ArithmeticError("observation distribution")
    return {
        "net": str(hits + ABSTAIN * defer - cost),
        "cost": str(cost),
        "map_hits": str(map_hits),
        "hits": str(hits),
        "defer": str(defer),
        "identified": str(identified),
        "branches": branches,
    }


def support(state, paid, z):
    # Separate support proof. Integrate two independent noises given the same
    # latent cause and held event. Neither hypothetical report enters replay.
    unbought = opposite(paid)
    weights = {
        (u, v): sum(
            p * emission(h, y, unbought, u) * emission(h, y, unbought, v)
            for (h, y), p in state.items()
        )
        for u, v in product(S, repeat=2)
    }
    same = sum(p for (old, _), p in weights.items() if old == z)
    changed = sum(p for (old, new), p in weights.items() if old != new)
    if not 0 < same < 1 or sum(weights.values()) != 1:
        raise ArithmeticError("support")
    return {
        "unobserved_source": unbought,
        "old_matches_paid": str(same),
        "old_differs_from_fresh": str(changed),
        "historical_answer": None,
    }


def passive(h):
    # Fresh fair events with no calibration signal, outcome or intervention.
    return {
        f"{a}/{b}": str(
            sum(emission(h, y, "A", a) * emission(h, y, "B", b) for y in S) / 2
        )
        for a, b in product(S, repeat=2)
    }


def audit(paid, z, weights):
    actual = normalize(weights)
    if actual != refilter(opposite(paid), paid, z):
        raise ArithmeticError("wrong corrected posterior")
    states = replay(paid, z, actual)
    actions = {a: assess(actual, a) for a in ACTIONS}
    choices = {}
    for objective in ("net", "identified"):
        best = max(Q(row[objective]) for row in actions.values())
        choices[objective] = [k for k, v in actions.items() if Q(v[objective]) == best]
    return {
        "mass": str(sum(weights.values())),
        "stages": states,
        "actions": actions,
        "best": choices,
        "support": support(actual, paid, z),
    }


def study():
    records = {f"{s}/{z}": audit(s, z, v) for (s, z), v in actual_logs().items()}
    if len(records) != 4 or sum(Q(row["mass"]) for row in records.values()) != 1:
        raise ArithmeticError("bad transcript probabilities")
    laws = {s: passive(s) for s in SOURCES}
    if laws["A"] != laws["B"]:
        raise ArithmeticError("distinguishable passive causes")
    return {
        "records": records,
        "passive": laws,
        "fee": str(FEE),
        "abstain": str(ABSTAIN),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
