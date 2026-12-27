"""GOBY. Exact value of paying for a noisy report before a sequence of guesses."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import pairwise, product
from typing import NamedTuple

RATES = (Q(1, 64), Q(1, 3))
COST = Q(49, 100)
P = (Q(1, 4),) * 4  # slow +, slow -, fast +, fast -
ACTIONS = ("skip", "check")
MODES = ("optimal", "myopic", "never", "always")


class Value(NamedTuple):
    hits: Q
    checks: Q

    @property
    def net(self):
        return self.hits - self.checks * COST


EMPTY = Value(Q(), Q())


def prefer(skip, check):
    return int(check.net > skip.net)


@cache
def branches(state, act):
    """Report mass, unconditional hit contribution and next normalized belief."""
    result = []
    for report in (1, -1) if act else (0,):
        weights = [
            w * ((5 + 3 * report * g) / Q(10) if act else 1)
            for w, g in zip(state, (1, -1, 1, -1), strict=True)
        ]
        z = sum(weights)
        hit = max(weights[0] + weights[2], weights[1] + weights[3])
        nxt = []
        for offset, h in zip((0, 2), RATES, strict=True):
            pos, neg = weights[offset : offset + 2]
            nxt.extend((((1 - h) * pos + h * neg) / z, (h * pos + (1 - h) * neg) / z))
        result.append((z, hit, tuple(nxt)))
    return tuple(result)


def option(state, n, mode, act):
    if n < 1:
        raise ValueError("positive horizon required")
    hits = Q()
    calls = Q(act)
    following = mode[1:] if isinstance(mode, tuple) else mode
    for mass, right, nxt in branches(state, act):
        tail = plan(nxt, n - 1, following)[1] if n > 1 else EMPTY
        hits += right + mass * tail.hits
        calls += mass * tail.checks
    return Value(hits, calls)


@cache
def plan(state, n, mode):
    if n < 1:
        raise ValueError("positive horizon required")
    if isinstance(mode, tuple):
        if len(mode) != n or mode[0] not in (0, 1):
            raise ValueError("invalid schedule")
        act = mode[0]
    elif mode == "optimal":
        choices = tuple(option(state, n, mode, i) for i in (0, 1))
        act = prefer(*choices)
        return act, choices[act]
    elif mode == "myopic":
        act = prefer(*(option(state, 1, "never", i) for i in (0, 1)))
    elif mode in ("never", "always"):
        act = int(mode == "always")
    else:
        raise ValueError("unknown rule")
    return act, option(state, n, mode, act)


def paths(n):
    """Independent distribution on the complete hidden trajectories."""
    out = []
    for h in RATES:
        for seq in product((-1, 1), repeat=n):
            weight = Q(1, 4)
            for x, y in pairwise(seq):
                weight *= h if x != y else 1 - h
            out.append((seq, weight))
    return out


def expand(weighted, n, mode, forced=None):
    """Enumerate observations without filtering. Each node sees one common history.

    Weights include the probability of the observed prefix. Neither latent paths
    nor whether a guess was correct are available to the continuation policy.
    """
    if n == 0:
        return None, EMPTY
    choices = []
    now = []
    for act in (0, 1):
        calls = sum(w for _, w in weighted) * act
        hits = Q()
        immediate = Q()
        tail_checks = Q()
        for report in (-1, 1) if act else (None,):
            reduced = []
            mass = {-1: Q(), 1: Q()}
            for seq, w in weighted:
                if act:
                    w *= Q(4, 5) if seq[0] == report else Q(1, 5)
                mass[seq[0]] += w
                reduced.append((seq[1:], w))
            right = max(mass.values())
            immediate += right
            suffix = mode[1:] if isinstance(mode, tuple) else mode
            future = expand(reduced, n - 1, suffix)[1]
            hits += right + future.hits
            tail_checks += future.checks
        now.append(Value(immediate, calls))
        choices.append(Value(hits, calls + tail_checks))
    if forced is not None:
        pick = forced
    elif isinstance(mode, tuple):
        pick = mode[0]
    elif mode == "optimal":
        pick = int(choices[1].net > choices[0].net)
    elif mode == "myopic":
        pick = int(now[1].net > now[0].net)
    else:
        pick = int(mode == "always")
    return pick, choices[pick]


def describe(answer):
    act, v = answer
    return {
        "first": ACTIONS[act],
        "hits": str(v.hits),
        "checks": str(v.checks),
        "later_checks": str(v.checks - act),
        "fees": str(v.checks * COST),
        "net": str(v.net),
    }


def audit(n):
    latent = paths(n) if n <= 4 else None
    if latent and sum(w for _, w in latent) != 1:
        raise ArithmeticError("invalid path mass")
    verified = 0
    scores = {}
    for mode in MODES:
        answer = plan(P, n, mode)
        if latent:
            if answer != expand(latent, n, mode):
                raise ArithmeticError("path mismatch")
            verified += 1
        scores[mode] = describe(answer)
    # Lexicographic order prefers skipping at the first differing time.
    best = None
    for schedule in product((0, 1), repeat=n):
        answer = plan(P, n, schedule)
        if latent:
            if answer != expand(latent, n, schedule):
                raise ArithmeticError("schedule mismatch")
            verified += 1
        if best is None or answer[1].net > best[1].net:
            best = answer
            chosen = schedule
    scores["fixed"] = describe(best) | {"schedule": list(chosen)}
    forced = {}
    for i, name in enumerate(ACTIONS):
        answer = i, option(P, n, "optimal", i)
        if latent:
            if answer != expand(latent, n, "optimal", forced=i):
                raise ArithmeticError("forced action mismatch")
            verified += 1
        forced[name] = describe(answer)
    return {
        "horizon": n,
        "policies": scores,
        "first_options": forced,
        "check_minus_skip": str(Q(forced["check"]["net"]) - Q(forced["skip"]["net"])),
        "adaptive_minus_fixed": str(Q(scores["optimal"]["net"]) - best[1].net),
        "latent_checks": verified,
    }


def calibration(agree):
    # Two past paid observations are coarsened to one equality flag. All their
    # costs are sunk. Simultaneous sign reversal makes both conditional means 0.
    likelihood = [
        (1 + (1 if agree else -1) * Q(9, 25) * (1 - 2 * h)) / 2 for h in RATES
    ]
    alpha = likelihood[0] / sum(likelihood)
    state = (alpha / 2, alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2)
    # Verify coarsening by summing both report signs and full hidden paths.
    masses = [Q() for _ in state]
    for j, h in enumerate(RATES):
        for x, y, z, u, v in product((-1, 1), repeat=5):
            if (u == v) != agree:
                continue
            w = Q(1, 4) * (h if x != y else 1 - h) * (h if y != z else 1 - h)
            w *= Q(4 if x == u else 1, 5) * Q(4 if y == v else 1, 5)
            masses[2 * j + int(z < 0)] += w
    if tuple(m / sum(masses) for m in masses) != state:
        raise ArithmeticError("coarsening mismatch")
    gap = option(state, 2, "optimal", 1).net - option(state, 2, "optimal", 0).net
    if gap != -Q(9, 100) + Q(61, 320) * alpha:
        raise ArithmeticError("two-step gap")
    return {
        "probability": str(sum(masses)),
        "mean": str(state[0] - state[1] + state[2] - state[3]),
        "slow": str(alpha),
        "gap": str(gap),
        **describe(plan(state, 2, "optimal")),
    }


def study():
    cases = [audit(n) for n in range(1, 9)]
    return {
        "cost": str(COST),
        "rates": list(map(str, RATES)),
        "cases": cases,
        "latent_checks": sum(z["latent_checks"] for z in cases),
        "calibration": {
            "agree": calibration(True),
            "differ": calibration(False),
            "strict_slow_threshold": str(Q(144, 305)),
        },
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
