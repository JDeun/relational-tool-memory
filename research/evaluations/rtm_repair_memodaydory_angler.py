"""ANGLER. When can randomized terminal rewards teach a two-stage policy?"""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

SIGNS = (-1, 1)
INITIAL = tuple(product(SIGNS, repeat=3))
FEES = range(17)
QUALITY = (Q(1, 2), Q(5, 8), Q(3, 4), Q(7, 8), Q(1))


class Wire(NamedTuple):
    h: int
    s: int
    t: int
    d: int


WIRES = tuple(Wire(*args) for args in product(SIGNS, SIGNS, SIGNS, (0, 1)))


def hit(wire, initial, a, z, b):
    x, w, c = initial
    u = wire.h * c * a
    v = wire.s * x if z < 0 else wire.t * w
    return Q(16 + 3 * u + (8 + 3 * u) * b * a**wire.d * v, 32)


def log(wire, initial, behavior=None):
    """Conditional on the initial reports. Hide rewards of unchosen actions."""
    for a, z, b in product(SIGNS, repeat=3):
        if behavior is not None:
            if a != behavior[0] or b != behavior[1][a, z]:
                continue
            mass = Q(1, 2)
        else:
            mass = Q(1, 8)
        p = hit(wire, initial, a, z, b)
        yield a, z, b, 1, mass * p
        yield a, z, b, -1, mass * (1 - p)


def regress(records):
    first = total = Q()
    numer = {}
    denom = {}
    for a, z, b, d, p in records:
        total += p
        first += p * a * d
        numer[a, z] = numer.get((a, z), 0) + p * b * d
        denom[a, z] = denom.get((a, z), 0) + p
    if total != 1:
        raise ValueError("invalid record law")
    return first, {k: x / denom[k] for k, x in numer.items()}


def choose(score, price):
    return 1 if score >= price else -1


def evaluate(wire, initial, a, policy, q):
    # z is observed before b. The independent imitation error is averaged out.
    return sum(
        (q if b == policy[a, z] else 1 - q) * hit(wire, initial, a, z, b) / 2
        for z, b in product(SIGNS, repeat=2)
    )


def optimum(wire, initial):
    return {
        (a, z): max(SIGNS, key=lambda b: hit(wire, initial, a, z, b))
        for a, z in product(SIGNS, repeat=2)
    }


def identify(wire, initial):
    x, w, c = initial
    first, second = regress(log(wire, initial))
    if first != Q(3 * wire.h * c, 16):
        raise ArithmeticError("first contrast")
    policy = {key: choose(value, 0) for key, value in second.items()}
    if policy != optimum(wire, initial):
        raise ArithmeticError("second decision")
    for (a, z), value in second.items():
        v = wire.s * x if z < 0 else wire.t * w
        if value != Q((8 + 3 * wire.h * c * a) * a**wire.d * v, 16):
            raise ArithmeticError("second contrast")
    return first, policy


def decision_rows(quality, learned):
    fee_counts = {fee: {"ties": 0, "wrong": 0, "loss": Q()} for fee in FEES}
    margins = set()
    for (wire, initial), (first, policy) in learned.items():
        p = {a: evaluate(wire, initial, a, policy, quality) for a in SIGNS}
        gap = p[1] - p[-1]
        sign = wire.h * initial[2]
        if gap != sign * quality * Q(12, 32):
            raise ArithmeticError("imitation gap")
        if sign > 0:
            margins.add(32 * gap)
        for fee, stats in fee_counts.items():
            price = Q(fee, 32)
            # Enumerated net rewards, breaking ties in favor of a=+1.
            net = {-1: p[-1], 1: p[1] - price}
            best = max(SIGNS, key=lambda a: (net[a], a))
            raw = choose(first, price)
            future = choose(2 * quality * first, price)
            if future != best:
                raise ArithmeticError("future-aware policy")
            stats["ties"] += net[1] == net[-1]
            stats["wrong"] += best != raw
            stats["loss"] += net[best] - net[raw]
    if len(margins) != 1:
        raise ArithmeticError("wiring-specific thresholds")
    return {
        "positive_case_threshold_units": str(margins.pop()),
        "matching_fees": [f for f, v in fee_counts.items() if not v["wrong"]],
        "mismatching_fees": [f for f, v in fee_counts.items() if v["wrong"]],
        "strict_loss_fees": [f for f, v in fee_counts.items() if v["loss"] > 0],
        "tie_fees": [f for f, v in fee_counts.items() if v["ties"]],
        "wrong_counts": [v["wrong"] for v in fee_counts.values()],
        "mean_net_loss": [str(v["loss"] / len(learned)) for v in fee_counts.values()],
        "future_decisions_checked": len(learned) * len(FEES),
    }


def selection():
    # A free positive action is optimal at collection. Later a changed fee
    # can reverse the decision even if the physical mechanism is unchanged.
    wire = Wire(1, 1, 1, 0)
    initial = (1, 1, 1)
    raw, policy = identify(wire, initial)
    payoffs = {a: evaluate(wire, initial, a, policy, Q(1)) for a in SIGNS}
    start = max(SIGNS, key=payoffs.get)
    selected = list(log(wire, initial, (start, policy)))
    biased, partial = regress(selected)
    future_price = Q(16, 32)
    chosen = choose(biased, future_price)
    actual = choose(payoffs[1] - payoffs[-1], future_price)
    if actual == chosen or len(partial) != 2:
        raise ArithmeticError("selection witness")
    # A separate nonparametric witness. Both laws reproduce every selected
    # record and the same zero-price optimum. Only an unobserved arm differs.
    # The alternate law is not assumed to obey the registered parametric family.
    other = Q(28, 32)
    test_fee = Q(8, 32)
    choices = [choose(payoffs[1] - unseen, test_fee) for unseen in (payoffs[-1], other)]
    if not other < payoffs[1] or choices[0] == choices[1]:
        raise ArithmeticError("alias")
    return {
        "wire": wire,
        "initial": initial,
        "collection_fee": "0",
        "paid_first": start,
        "observed_actions": [[a, z, b] for a, z, b, d, _ in selected if d == 1],
        "randomized_aD": str(raw),
        "logged_aD": str(biased),
        "optimized_contrast": str(payoffs[1] - payoffs[-1]),
        "observed_hit": str(payoffs[start]),
        "transfer_fee": str(future_price),
        "naive_choice": chosen,
        "best_choice": actual,
        "transfer_loss": str(
            payoffs[actual] - payoffs[chosen] + future_price * (chosen - actual) / 2
        ),
        "nonparametric": {
            "fee": str(test_fee),
            "unobserved_hit_hypotheses": [str(payoffs[-1]), str(other)],
            "best_choices": choices,
        },
    }


def audit():
    learned = {(wire, x): identify(wire, x) for wire in WIRES for x in INITIAL}
    return {
        "wires": len(WIRES),
        "contexts_per_wire": len(INITIAL),
        "fee_units": "1/32",
        "fees": list(FEES),
        "positive_raw_threshold_units": 6,
        "second_checks": 4 * len(learned),
        "quality": {str(q): decision_rows(q, learned) for q in QUALITY},
        "selection": selection(),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, separators=(",", ":")))
