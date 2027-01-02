"""BLOWFISH. A fresh request and rereading a past outcome have different laws.

Observations are raw sensor signs multiplied by visible U. Targets, in order,
are the ordinary and perfectly executed directions. The old positive ordinary
observation and the first request/report are compulsory and already paid.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

SIGNS = (1, -1)
ANSWERS = tuple(product(SIGNS, repeat=2))
HIDDEN = tuple(product(("U", "X"), SIGNS, (True, False)))
STOP, READ, METER, NEW = "stop", "repeat_Y", "meter_X", "new_Y"
ACTIONS = (READ, METER, NEW)
COST = {STOP: Q(), READ: Q(1, 64), METER: Q(1, 32), NEW: Q(1, 16)}


def prior():
    # h has already generated the positive normalized ordinary observation.
    return tuple(
        Q((7 if h > 0 else 1) * (3 if executed else 1), 64) for _, h, executed in HIDDEN
    )


def chance(state, action, z, mistaken):
    cause, h, executed = state
    x = -1 if executed else 1
    if action == METER:
        mean = x
    elif action == NEW or (action == READ and mistaken):
        mean = -Q(h, 2) if cause == "X" else h
    elif action == READ:
        mean = h * x if cause == "X" else h
    else:
        raise ValueError("a receipt requires a purchase")
    return (1 + z * Q(3, 4) * mean) / 2


def update(law, action, z, mistaken=False):
    weights = tuple(w * chance(s, action, z, mistaken) for s, w in zip(HIDDEN, law))
    p = sum(weights)
    return p, tuple(w / p for w in weights)


def stop(law):
    target = dict.fromkeys(ANSWERS, Q())
    for (cause, h, _), p in zip(HIDDEN, law):
        target[h, h if cause == "U" else -h] += p
    pair = max(ANSWERS, key=target.get)
    return target[pair], (STOP, *pair)


def options(law, left, actions, mistaken):
    rows = {STOP: stop(law)}
    if left:
        for op in actions:
            value = -COST[op]
            children = []
            for z in SIGNS:
                p, child = update(law, op, z, mistaken)
                plans = options(child, left - 1, actions, mistaken)
                net, tree = max(plans.values(), key=lambda v: v[0])
                value += p * net
                children.append(tree)
            rows[op] = value, (op, *children)
    return rows


def receipt(cause, h, u, executed, sensor, z):
    # Independent structural evaluator. X changes only on compliance.
    x = -u if executed else u
    y = h * (x if cause == "X" else u)
    raw = x if sensor == METER else y
    return Q(7 if raw == u * z else 1, 8)


@cache
def joint(history, mistaken):
    """Joint masses of observed history and both targets, given old positive.

    The first report always shares execution with all original X readings.
    Under the misspecified model only subsequent Y readings get fresh draws.
    Integrate over the fresh U and compliance each time a fresh event occurs.
    """
    out = dict.fromkeys(ANSWERS, Q())
    for (cause, h, executed), u in product(HIDDEN, SIGNS):
        # 1/4 for (cause,h), 1/2 for U, old likelihood divided by its mass 1/2.
        p = Q(1, 4) * receipt(cause, h, 1, False, READ, 1) * Q(3 if executed else 1, 4)
        for i, (op, z) in enumerate(history):
            if op == NEW or (i > 0 and mistaken and op == READ):
                p *= sum(
                    Q(3 if ok else 1, 8) * receipt(cause, h, fresh_u, ok, READ, z)
                    for fresh_u, ok in product(SIGNS, (True, False))
                )
            else:
                p *= receipt(cause, h, u, executed, op, z)
        out[h, h if cause == "U" else -h] += p
    return out


def paths(tree, history):
    if tree[0] == STOP:
        yield history, tree[1:]
    else:
        for z, branch in zip(SIGNS, tree[1:]):
            yield from paths(branch, history + ((tree[0], z),))


def score(tree, initial, mistaken=False):
    """Evaluate the chosen terminal answers without refitting any decision."""
    denominator = sum(joint(initial, mistaken).values())
    hits, total = Q(), Q()
    calls = dict.fromkeys(ACTIONS, Q())
    for history, pick in paths(tree, initial):
        weights = joint(history, mistaken)
        p = sum(weights.values()) / denominator
        total += p
        hits += weights[pick] / denominator
        for action, _ in history[len(initial) :]:
            calls[action] += p
    if total != 1:
        raise ArithmeticError("path mass")
    fee = sum(n * COST[a] for a, n in calls.items())
    return {"joint": hits, "cost": fee, "net": hits - fee, "purchases": calls}


def brute(initial, actions, mistaken):
    """Exhaust all contingent purchase schedules, taking each leaf's best pair."""
    denominator = sum(joint(initial, mistaken).values())

    def terminal(history):
        law = joint(history, mistaken)
        fee = sum(COST[op] for op, _ in history[len(initial) :])
        return max(law.values()) - fee * sum(law.values())

    best = {STOP: terminal(initial) / denominator}
    for first in actions:
        values = []
        for later in product((STOP, *actions), repeat=2):
            total = Q()
            for z, second in zip(SIGNS, later):
                history = initial + ((first, z),)
                if second == STOP:
                    total += terminal(history)
                else:
                    total += sum(terminal(history + ((second, y),)) for y in SIGNS)
            values.append(total / denominator)
        best[first] = max(values)
    return best


def policy(initial, law, actions, mistaken):
    plans = options(law, 2, actions, mistaken)
    if {a: v for a, (v, _) in plans.items()} != brute(initial, actions, mistaken):
        raise ArithmeticError("Bellman and schedule enumeration disagree")
    chosen = max(plans, key=lambda a: plans[a][0])
    best, tree = plans[chosen]
    forced = {}
    for a, (value, branch) in plans.items():
        if score(branch, initial, mistaken)["net"] != value:
            raise ArithmeticError("path versus policy")
        forced[a] = {
            "assumed_net": value,
            "assumed_gap": best - value,
            "actual": score(branch, initial),
            "tree": branch,
        }
    return {
        "first": chosen,
        "assumed_net": best,
        "actual": forced[chosen]["actual"],
        "tree": tree,
        "forced_first": forced,
    }


def case(z):
    # The first response is real in all models, including the mistaken one.
    mass, law = update(prior(), READ, z)
    initial = ((READ, z),)
    if mass != sum(joint(initial, False).values()) or joint(initial, True) != joint(
        initial, False
    ):
        raise ArithmeticError("mandatory observation")
    policies = {
        "optimal": policy(initial, law, ACTIONS, False),
        "no_meter": policy(initial, law, (READ, NEW), False),
        "mistaken": policy(initial, law, ACTIONS, True),
    }
    ceiling = policies["optimal"]["actual"]["net"]
    for row in policies.values():
        row["actual_loss"] = ceiling - row["actual"]["net"]
        if row["actual_loss"] < 0:
            raise ArithmeticError("negative regret")
        for option in row["forced_first"].values():
            option["actual_loss"] = ceiling - option["actual"]["net"]
    return {"probability": mass, "posterior": law, "policies": policies}


def study():
    rows = {str(z): case(z) for z in SIGNS}
    totals = {}
    for method in ("optimal", "no_meter", "mistaken"):
        totals[method] = {
            key: sum(
                row["probability"] * row["policies"][method]["actual"][key]
                for row in rows.values()
            )
            for key in ("joint", "cost", "net")
        }
    for row in totals.values():
        row["loss"] = totals["optimal"]["net"] - row["net"]
    # Witness under cause X. h and U cancel from the probability that two
    # normalized outcome reports agree. Only a fresh request can redraw X.
    accuracy = Q(7, 8)
    same = accuracy**2 + (1 - accuracy) ** 2
    new = Q(10, 16) * same + Q(6, 16) * (1 - same)
    if same == new:
        raise ArithmeticError("missing contrast")
    for op, expected in ((READ, same), (NEW, new)):
        observed = (
            sum(joint(((READ, z), (op, z)), False)[h, -h] for h, z in ANSWERS) * 2
        )
        if observed != expected:
            raise ArithmeticError("execution persistence")
    return {
        "first_report": rows,
        "average": totals,
        "costs": COST,
        "agreement_given_X": {"repeat_Y": same, "new_Y": new},
        "posterior_order": HIDDEN,
        "policy_order": [STOP, *ACTIONS],
        "trees": "Purchase, positive child, negative child. Stop gives ordinary then perfect intervention direction. Normalize readings by U.",
        "charged": "Only additional purchases. The first request, Y and earlier ordinary receipt are common.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
