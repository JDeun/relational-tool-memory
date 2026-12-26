"""BALLAST. Optimal observation with an unknown persistent environment.

Rollouts store (hits, requests) per environment as integer numerators over
64**remaining, including draws marginalized at a stop. Likelihoods are for
one ordered path. Only the forced-prefix sweep adds the multinomial factor.
"""

import json
from fractions import Fraction as F
from math import comb

LAWS = {
    "hawser": ((17, 15, 25, 7), (25, 7, 17, 15)),
    "ballast": ((8, 16, 32, 8), (15, 9, 25, 15)),
}
HORIZONS = (1, 2, 3, 4, 8, 16, 32)
ROOT = (0, 0, 0, 0)
ZERO = ((0, 0), (0, 0))


def _states(n):
    for a in range(n + 1):
        for b in range(n - a + 1):
            rest = n - a - b
            for c in range(rest + 1):
                yield (a, b, c, rest - c)


def _children(c):
    return tuple(c[:i] + (c[i] + 1,) + c[i + 1 :] for i in range(4))


def _node(laws, c):
    a, b, d, e = c
    mass = tuple(x**a * y**b * z**d * w**e for x, y, z, w in laws)
    joint = tuple(mass[0] * l + mass[1] * r for l, r in zip(*laws, strict=True))
    # Keep on an exact tie, separately for each observed Z.
    i = 2 if joint[2] >= joint[0] else 0
    j = 3 if joint[3] >= joint[1] else 1
    hits = tuple(row[i] + row[j] for row in laws)
    return mass, hits


def _value(pair, mass):
    return sum((50 * h - c) * w for (h, c), w in zip(pair, mass, strict=True))


def _request(laws, hits, unit, children):
    return tuple(
        (
            hits[e] * unit + sum(law[i] * children[i][e][0] for i in range(4)),
            64 * unit + sum(law[i] * children[i][e][1] for i in range(4)),
        )
        for e, law in enumerate(laws)
    )


def _rates(pair, length, scale):
    def rate(hit, calls, den):
        if not (0 <= hit <= den and 0 <= calls <= den):
            raise ArithmeticError("Invalid expected count")
        return {
            "accuracy": F(hit, den),
            "calls": F(calls, den),
            "utility": F(50 * hit - calls, 50 * den),
        }

    den = length * scale
    return {
        "mean": rate(pair[0][0] + pair[1][0], pair[0][1] + pair[1][1], 2 * den),
        "byEnvironment": [rate(h, c, den) for h, c in pair],
    }


def _validate(laws, horizon):
    if type(horizon) is not int or horizon < 1 or len(laws) != 2:
        raise ValueError("Expected two environments and a positive horizon")
    for row in laws:
        if (
            len(row) != 4
            or any(type(x) is not int or x <= 0 for x in row)
            or sum(row) != 64
        ):
            raise ValueError("Expected positive cell counts summing to 64")
    base = sum(laws[0][2:])
    if base < 32 or base != sum(laws[1][2:]):
        raise ValueError("Feedback without a check must leave the posterior unchanged")
    return base


def _solve(laws, horizon):
    """Backward induction and all forced-prefix lengths in one lattice pass.

    With uninformative A the value above baseline satisfies V_h=max(0,Q_h)
    where Q_h is immediate gain plus expected V_{h-1}. Starting at V_0=0,
    monotonicity makes V_h >= V_{h-1}, the value of delaying one case.
    """
    base = _validate(laws, horizon)
    scale = 64**horizon
    ask = set()
    greedy = set()
    suffix = {c: (ZERO, ZERO) for c in _states(horizon)}
    sweeps = {}
    for t in reversed(range(horizon)):
        remaining = horizon - t
        unit = 64 ** (remaining - 1)
        stop = ((base * remaining * unit, 0),) * 2
        layer = {}
        total = [0, 0]
        forced = [0, 0]
        continuation = [[0, 0], [0, 0]]
        for c in _states(t):
            mass, hits = _node(laws, c)
            nxt = [suffix[x] for x in _children(c)]
            trial = _request(laws, hits, unit, [x[0] for x in nxt])
            best = short = stop
            if _value(trial, mass) > _value(stop, mass):
                best = trial
                ask.add(c)
            if (
                sum(w * (50 * (h - base) - 64) for w, h in zip(mass, hits, strict=True))
                > 0
            ):
                short = _request(laws, hits, unit, [x[1] for x in nxt])
                greedy.add(c)
            if _value(best, mass) < _value(short, mass):
                raise ArithmeticError("Myopic value exceeds optimum")
            layer[c] = (best, short)
            multiplicity = (
                comb(t, c[0]) * comb(t - c[0], c[1]) * comb(c[2] + c[3], c[2])
            )
            for e in (0, 1):
                weight = multiplicity * mass[e]
                total[e] += weight
                forced[e] += weight * hits[e] * unit
                continuation[e][0] += weight * short[e][0]
                continuation[e][1] += weight * short[e][1]
        if total != [64**t] * 2:
            raise ArithmeticError("Incorrect prefix probabilities")
        sweeps[t] = forced, continuation
        suffix = layer
    optimal, myopic = suffix[ROOT]
    prefix = [0, 0]
    candidates = []
    for n in range(horizon):
        forced, rest = sweeps[n]
        candidates.append(
            tuple((prefix[e] + rest[e][0], n * scale + rest[e][1]) for e in (0, 1))
        )
        for e in (0, 1):
            prefix[e] += forced[e]
    always = tuple((p, horizon * scale) for p in prefix)
    candidates.append(always)
    best_n = max(range(horizon + 1), key=lambda n: _value(candidates[n], (1, 1)))
    if candidates[0] != myopic:
        raise ArithmeticError("Greedy prefix mismatch")
    oracle = []
    for law in laws:
        hits = max(law[0], law[2]) + max(law[1], law[3])
        use = 50 * (hits - base) > 64
        oracle.append(
            (
                horizon * (hits if use else base) * (scale // 64),
                horizon * scale * int(use),
            )
        )
    policies = {
        "optimal": optimal,
        "myopic": myopic,
        "always": always,
        "prefix": candidates[best_n],
        "oracle": oracle,
    }
    if (
        not _value(oracle, (1, 1))
        >= _value(optimal, (1, 1))
        >= _value(candidates[best_n], (1, 1))
    ):
        raise ArithmeticError("Invalid policy ranking")
    return policies, best_n, ask, greedy


def _forward(laws, horizon, ask, greedy, mode, n, swap=False):
    """Propagate reachable paths. A switch affects only the actual law.

    A switched trial scores just the second half. Environment indices in
    its output refer to the actual *second-half* environment.
    """
    base = _validate(laws, horizon)
    if swap and horizon % 2:
        raise ValueError("Need even switch horizon")
    start = horizon // 2 if swap else 0
    active = {ROOT: [1, 1]}
    totals = [[0, 0], [0, 0]]
    done = [0, 0]
    silent = [0, 0]
    early = [0, 0]
    scale = 64**horizon
    for t in range(horizon):
        following = {}
        unit = 64 ** (horizon - t - 1)
        for c, weights in active.items():
            check = {
                "optimal": c in ask,
                "myopic": c in greedy,
                "always": True,
                "prefix": t < n or c in greedy,
            }[mode]
            if not check:
                for e, weight in enumerate(weights):
                    mass = weight * 64 * unit
                    done[e] += mass
                    if t <= start:
                        silent[e] += mass
                    if horizon - t > 2:
                        early[e] += mass
                    totals[e][0] += weight * base * (horizon - max(start, t)) * unit
                continue
            _, hits = _node(laws, c)
            children = _children(c)
            for e, weight in enumerate(weights):
                actual = 1 - e if swap and t >= start else e
                if t >= start:
                    totals[e][0] += weight * hits[actual] * unit
                    totals[e][1] += weight * 64 * unit
                for child, cell in zip(children, laws[actual], strict=True):
                    following.setdefault(child, [0, 0])[e] += weight * cell
        active = following
    for e in (0, 1):
        if done[e] + sum(row[e] for row in active.values()) != scale:
            raise ArithmeticError("Lost probability on forward paths")
    if swap:
        totals.reverse()
        silent.reverse()
    result = _rates(totals, horizon - start, scale)
    result["noRequests"] = F(sum(silent), 2 * scale)
    result["noRequestsByEnvironment"] = [F(x, scale) for x in silent]
    return result, F(sum(early), 2 * scale)


def evaluate(laws, horizon):
    policies, n, ask, greedy = _solve(laws, horizon)
    scale = 64**horizon
    result = {"horizon": horizon, "bestN": n, "policies": {}}
    for mode, counts in policies.items():
        expected = _rates(counts, horizon, scale)
        if mode != "oracle":
            actual, early = _forward(laws, horizon, ask, greedy, mode, n)
            if any(actual[k] != v for k, v in expected.items()):
                raise ArithmeticError("Forward and backward values disagree")
            if mode == "optimal":
                result["canStopBeforeLastTwo"] = early > 0
                result["earlyStopProbability"] = early
            expected = actual
        result["policies"][mode] = expected
    return result


def stress(laws, horizon):
    """Unannounced reversal versus a diagnostic restart at a known boundary."""
    if horizon < 2 or horizon % 2:
        raise ValueError("Expected two equal nonempty halves")
    _, n, ask, greedy = _solve(laws, horizon)
    half = evaluate(laws, horizon // 2)
    return {
        "carriedBestN": n,
        "resetBestN": half["bestN"],
        "unannounced": {
            mode: _forward(laws, horizon, ask, greedy, mode, n, True)[0]
            for mode in ("optimal", "myopic", "always", "prefix")
        },
        "boundaryReset": {k: v for k, v in half["policies"].items() if k != "oracle"},
    }


def report():
    return {
        name: {
            "stationary": [evaluate(laws, h) for h in HORIZONS],
            "secondHalf": stress(laws, 32),
        }
        for name, laws in LAWS.items()
    }


if __name__ == "__main__":
    print(
        json.dumps(report(), default=float, sort_keys=True, indent=2, allow_nan=False)
    )
