"""ARCTICTERN. Exact finite-horizon audit selection under changing freshness."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

PRIOR, FLIP = Q(7, 8), Q(1, 8)
BASE, FIRST, RESET = Q(3, 4), Q(1, 16384), Q(1, 1024)
FEES = (Q(0), Q(1, 1024), Q(1, 256), Q(1, 64))
STRESS = (Q(0), Q(1, 2))
HORIZON = 8


def freshness(q):
    return (1 + 2 * q) / 4


def predict(q, flip):
    return flip + (1 - 2 * flip) * q


def branches(q, audit):
    if not audit:
        return ((Q(1), q),)
    p = freshness(q)
    return ((p, 3 * q / (4 * p)), (1 - p, q / (4 * (1 - p))))


class Event(NamedTuple):
    net: Q
    hit: Q
    trust: Q
    reset: Q
    action: int


def event(q, action):
    # Each sign eligible for reset contributes 15p/128 and 7/128 to
    # unconditional trust in the strong and weak candidate, respectively.
    p = freshness(q)
    trust = action * (15 * p + 7) / 128
    hit = BASE + action * (15 * p - 7) / 1024
    reset = (Q(0), Q(13, 32), Q(1))[action]
    return Event(hit - FIRST * (action > 0) - RESET * reset, hit, trust, reset, action)


@cache
def best(q):
    return max((event(q, a) for a in range(3)), key=lambda e: e.net)


def optimizer(fee):
    """Only the audit bit updates the belief, never operational feedback."""

    @cache
    def solve(n, q):
        if not n:
            return Q(0), False
        values = []
        for audit in (False, True):
            value = -fee * audit
            for prob, r in branches(q, audit):
                future, _ = solve(n - 1, predict(r, FLIP))
                value += prob * (best(r).net + future)
            values.append(value)
        return max(values), values[1] > values[0]

    return solve


def signed(mean, sign):
    return (1 + mean * sign) / 2


@cache
def enumerated(good, action):
    """Independent one-event sum over E, F, F' and reset freshness."""
    value = Q(0)
    for strong in (False, True):
        r = Q(3 if strong else 1, 4)
        b = 1 - r
        p = (Q(3, 4) if good else Q(1, 4)) if strong else Q(1)
        for e, f, f2 in product((-1, 1), repeat=3):
            weight = signed(r, e) * signed(b, f) * signed(b, f2) / 2
            active = action == 2 or (action == 1 and e * f == -1)
            trust = active * (e * f != e * f2) * p
            hit = (1 - trust) * BASE + trust * signed(r, 1)
            value += weight * (hit - FIRST * (action > 0) - RESET * active)
    return value


def direct(n, fee, prior=PRIOR):
    """Optimize using unnormalized masses and explicitly enumerated payoffs."""

    @cache
    def solve(left, good, bad):
        if not left:
            return Q(0)

        def act(g, b):
            immediate = max(
                g * enumerated(True, a) + b * enumerated(False, a) for a in range(3)
            )
            return immediate + solve(left - 1, (7 * g + b) / 8, (g + 7 * b) / 8)

        idle = act(good, bad)
        checked = act(3 * good / 4, bad / 4) + act(good / 4, 3 * bad / 4)
        return max(idle, checked - fee * (good + bad))

    return solve(n, prior, 1 - prior)


def schedules(n):
    """Return gross values in mask order, bit 0 being the first epoch."""

    @cache
    def visit(left, q):
        if not left:
            return (Q(0),)
        values = [Q(0)] * (1 << left)
        for audit in (0, 1):
            for prob, r in branches(q, audit):
                now = best(r).net
                for mask, future in enumerate(visit(left - 1, predict(r, FLIP))):
                    values[2 * mask + audit] += prob * (now + future)
        return tuple(values)

    return visit(n, PRIOR)


def periods(mask, n):
    return [i + 1 for i in range(n) if mask & (1 << i)]


def evaluate(n, fee, flip, choose, stale=False):
    """Freeze decisions at nominal drift while propagating actual joint mass."""
    totals = dict.fromkeys(
        ("audits", "checks", "resets", "trust", "hit", "reopen"), Q(0)
    )
    actions = [Q(0)] * 3
    audits = [Q(0)] * n
    frontier = [(PRIOR, PRIOR, 1 - PRIOR, False, False)]
    for t in range(n):
        following = []
        for q, g, b, ignored, reopened in frontier:
            audit = choose(t, q)
            audits[t] += (g + b) * audit
            masses = ((3 * g / 4, b / 4), (g / 4, 3 * b / 4)) if audit else ((g, b),)
            for (_, r), (a, z) in zip(branches(q, audit), masses, strict=True):
                action = best(PRIOR if stale else r).action
                mass = a + z
                e = event(a / mass, action)
                actions[action] += mass
                totals["checks"] += mass * (action > 0)
                totals["resets"] += mass * e.reset
                totals["trust"] += mass * e.trust
                totals["hit"] += mass * e.hit
                opening = ignored and action > 0 and not reopened
                totals["reopen"] += mass * opening
                following.append(
                    (
                        predict(r, FLIP),
                        (1 - flip) * a + flip * z,
                        flip * a + (1 - flip) * z,
                        ignored or not action,
                        reopened or opening,
                    )
                )
        frontier = following
    if sum(actions) != n or not 0 <= totals["reopen"] <= 1:
        raise ArithmeticError("invalid decision mass")
    totals["audits"] = sum(audits)
    cost = totals["audits"] * fee + totals["checks"] * FIRST + totals["resets"] * RESET
    return {
        **totals,
        "audit_probability": audits,
        "action_counts": actions,
        "mean_hit": totals["hit"] / n,
        "mean_net": (totals["hit"] - cost) / n,
    }


def oracle(n, flip):
    q, total = PRIOR, Q(0)
    for _ in range(n):
        total += q * best(Q(1)).net + (1 - q) * best(Q(0)).net
        q = predict(q, flip)
    return total / n


def compare(n, fee, gross):
    solve = optimizer(fee)
    value, _ = solve(n, PRIOR)
    other = direct(n, fee)
    net = [v - fee * mask.bit_count() for mask, v in enumerate(gross)]

    # Prefer fewer paid probes, then skipping the earliest different epoch.
    def ranked(m):
        skips = tuple(not (m & (1 << i)) for i in range(n))
        return net[m], -m.bit_count(), skips

    mask = max(range(len(net)), key=ranked)
    rows = {}
    for flip in (FLIP, *STRESS):
        adaptive = evaluate(n, fee, flip, lambda t, q: solve(n - t, q)[1])
        fixed = evaluate(n, fee, flip, lambda t, q: bool(mask & (1 << t)))
        stale = evaluate(n, fee, flip, lambda t, q: False, stale=True)
        none = evaluate(n, fee, flip, lambda t, q: False)
        periodic = {
            str(k): evaluate(n, fee, flip, lambda t, q, k=k: t % k == 0)
            for k in range(1, n + 1)
        }
        upper = oracle(n, flip)
        score = adaptive["mean_net"]
        if score > upper:
            raise ArithmeticError("state oracle exceeded")
        if flip == FLIP and not (
            score * n == value == other and value >= net[mask] == n * fixed["mean_net"]
        ):
            raise ArithmeticError("forward, backward or direct values disagree")
        rows[str(flip)] = {
            "adaptive": adaptive,
            "frozen_best_schedule": fixed,
            "stale": stale,
            "no_audit": none,
            "periodic": periodic,
            "state_oracle": upper,
            "minus_fixed": score - fixed["mean_net"],
            "minus_no_audit": score - none["mean_net"],
            "minus_stale": score - stale["mean_net"],
            "minus_fallback": score - BASE,
        }
    return {
        "direct_nominal_mean_net": other / n,
        "scheduled_epochs": periods(mask, n),
        "best_schedule_ties": net.count(net[mask]),
        "by_actual_flip": rows,
    }


def main():
    gross = schedules(HORIZON)
    results = {str(fee): compare(HORIZON, fee, gross) for fee in FEES}
    return {
        "epochs": HORIZON,
        "initial_good": PRIOR,
        "assumed_flip": FLIP,
        "schedules": len(gross),
        "reopen": "Probability of any positive action after action 0, not realized trust.",
        "counts": "Expected totals over all epochs unless labeled mean or probability.",
        "fees": results,
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2, default=str))
