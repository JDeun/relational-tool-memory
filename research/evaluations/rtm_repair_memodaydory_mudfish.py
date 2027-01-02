"""MUDFISH. Repeated calibrations with a persistent device-specific polarity."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

RATES = (Q(), Q(1, 16), Q(1, 8), Q(1, 4), Q(3, 8), Q(1, 2))
FEES = (Q(), Q(1, 128), Q(1, 32), Q(1, 8))
SIGNS = (-1, 1)
STATES = tuple(product(SIGNS, repeat=3))
STOP = -1
RULES = {"same_same": (0, 0, 0), "same_other": (0, 0, 1), "different_first": (0, 1, 0)}


def prior(q):
    if not 0 <= q <= 1:
        raise ValueError("invalid inversion probability")
    return tuple(
        (q if a < 0 else 1 - q) * (q if b < 0 else 1 - q) / 2 for _, a, b in STATES
    )


@cache
def observe(weights, device, sign):
    # Only the final readout error is renewed, never either device's polarity.
    if device not in (0, 1) or sign not in SIGNS:
        raise ValueError("invalid calibration")
    factors = tuple(
        w * (7 if state[0] * state[device + 1] == sign else 1)
        for w, state in zip(weights, STATES, strict=True)
    )
    total = sum(factors)
    return total / 8, tuple(w / total for w in factors)


class Plan(NamedTuple):
    hit: Q
    calls: Q
    action: int
    answer: int
    children: tuple

    def net(self, fee):
        return self.hit - fee * self.calls

    def display(self):
        if self.action == STOP:
            return "+" if self.answer == 1 else "-"
        return [self.action, *(child.display() for child in self.children)]


def finish(weights):
    positive = sum(w for w, state in zip(weights, STATES, strict=True) if state[0] == 1)
    return Plan(
        max(positive, 1 - positive), Q(), STOP, 1 if 2 * positive >= 1 else -1, ()
    )


def ask(weights, device, follow):
    branches = []
    hit = Q()
    calls = Q(1)
    for sign in SIGNS:
        mass, new = observe(weights, device, sign)
        node = follow(sign, new)
        hit += mass * node.hit
        calls += mass * node.calls
        branches.append(node)
    return Plan(hit, calls, device, 0, tuple(branches))


@cache
def solve(weights, left, fee, devices):
    best = finish(weights)
    if left:

        def continuation(_, new):
            return solve(new, left - 1, fee, devices)

        for i in range(devices):
            candidate = ask(weights, i, continuation)
            if candidate.net(fee) > best.net(fee):
                best = candidate
    return best


def fixed(weights, commands, history=()):
    if len(history) == 3 or (len(history) == 2 and history[0] == history[1]):
        return finish(weights)
    return ask(
        weights,
        commands[len(history)],
        lambda sign, new: fixed(new, commands, history + (sign,)),
    )


def latent_paths(plan, state, mass, depth=0):
    if plan.action == STOP:
        yield mass, mass * (plan.answer == state[0]), mass * depth
        return
    hidden = state[0] * state[plan.action + 1]
    for sign, child in zip(SIGNS, plan.children, strict=True):
        prob = Q(7, 8) if sign == hidden else Q(1, 8)
        yield from latent_paths(child, state, mass * prob, depth + 1)


def verify(plan, weights):
    # Independent path sum through the actual fixed device states.
    total = hit = calls = Q()
    for state, w in zip(STATES, weights, strict=True):
        for mass, correct, cost in latent_paths(plan, state, w):
            total += mass
            hit += correct
            calls += cost
    if total != 1 or hit != plan.hit or calls != plan.calls:
        raise ArithmeticError("path sum differs from posterior recursion")


def confidence(q):
    weights = prior(q)
    for _ in range(3):
        _, weights = observe(weights, 0, 1)
    true = sum(w for w, s in zip(weights, STATES, strict=True) if s[0] == 1)
    closed = (343 * (1 - q) + q) / 344
    # False iid model has the right single-read accuracy but redraws
    # device polarity at every use instead of once per tool.
    r = (7 * (1 - q) + q) / 8
    iid = r**3 / (r**3 + (1 - r) ** 3)
    if true != closed or (q <= Q(1, 2) and iid < true):
        raise ArithmeticError("three-positive posterior mismatch")
    return {
        "same_device": true,
        "iid_same_marginal": iid,
        "overstatement": iid - true,
        "omit_device_error": Q(343, 344),
    }


def setting(q, fee):
    weights = prior(q)
    policies = {"one": solve(weights, 3, fee, 1), "two": solve(weights, 3, fee, 2)}
    policies.update({key: fixed(weights, schedule) for key, schedule in RULES.items()})
    peak = policies["two"].net(fee)
    out = {}
    for key, plan in policies.items():
        verify(plan, weights)
        if plan.net(fee) > peak:
            raise ArithmeticError("unrestricted policy was suboptimal")
        if key in RULES and plan.calls < 2:
            raise ArithmeticError("fixed rule stopped too early")
        out[key] = {
            "hit": plan.hit,
            "calls": plan.calls,
            "net": plan.net(fee),
            "gap_from_two": peak - plan.net(fee),
            "tree": plan.display(),
        }
    return {"fee": fee, "policies": out}


def audit():
    rows = [
        {
            "q": q,
            "three_positive": confidence(q),
            "cases": [setting(q, fee) for fee in FEES],
        }
        for q in RATES
    ]
    return {
        "rows": rows,
        "fixed_schedules": RULES,
        "note": "Trees are [device, negative branch, positive branch] with +/- terminal answers. Only fixed rules require the first two checks. The iid contrast preserves one-read accuracy but incorrectly resamples device polarity.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )
