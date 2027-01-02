"""MARLINE. Reachable histories and exact loss of sensitivity to b.

Each history lists S/C in time order, with just S at the last time.
Within each string the bits follow the requested mode order.
"""

import json
from fractions import Fraction
from itertools import combinations, product


def likelihood(state, signals, references, twice_rho):
    """Return an integer likelihood in units of 1/32 per pair or 1/4 per S."""
    g, *replies = state
    weights = (3, 1)
    value = 1
    for i, reply in enumerate(replies):
        u = signals[i] ^ g ^ reply
        value *= weights[u]
        if references is not None:
            v = references[i] ^ g
            value *= (2 - twice_rho) * weights[v] + 4 * twice_rho * (u == v)
    return value


def histories(width, steps, twice_rho):
    """Enumerate unnormalized joint masses of each path and final latent state."""
    states = tuple(product((0, 1), repeat=width + 1))
    bits = tuple(product((0, 1), repeat=width))
    transition = tuple(
        tuple(7 ** sum(a == b for a, b in zip(x, y)) for x in states) for y in states
    )

    def observations(paired):
        for s, c in product(bits, bits if paired else (None,)):
            label = "".join(map(str, s))
            if c is not None:
                label += "/" + "".join(map(str, c))
            yield label, tuple(likelihood(x, s, c, twice_rho) for x in states)

    past = tuple(observations(True))
    current = tuple(observations(False))
    denominator = len(states) * (32**width * 8 ** (width + 1)) ** (steps - 1) * 4**width

    def visit(history, prior):
        last = len(history) == steps - 1
        for label, obs in current if last else past:
            weights = tuple(p * w for p, w in zip(prior, obs))
            if not any(weights):
                continue
            path = history + (label,)
            if last:
                yield path, weights, denominator
            else:
                predicted = tuple(
                    sum(p * t for p, t in zip(weights, row)) for row in transition
                )
                yield from visit(path, predicted)

    yield from visit((), (1,) * len(states))


def slopes(modes, weights):
    """Component slopes in b at a=0 and a=1, scaled by the total weight."""
    width = len(modes)
    rows = []
    for displayed in (0, 1):
        delta = [0] * (2**width)
        for state, mass in zip(product((0, 1), repeat=width + 1), weights):
            g, *replies = state
            x = displayed ^ g
            # At second bit 0 both answers equal x. At 1, setting 01
            # gives (1, 0), while setting 11 gives the latent replies.
            delta[x * (2**width - 1)] -= mass
            answer = 0
            for mode, reply in zip(modes, replies):
                answer = 2 * answer + (reply if x else 1 - mode)
            delta[answer] += mass
        rows.append(delta)
    if width == 1:
        return {"single" + str(modes[0]): ((rows[0][1], rows[1][1]),)}
    first = tuple(sum(row[2:]) for row in rows)
    return {"jointFirst": (first,), "jointFull": tuple(zip(*rows))}


def minima(lines):
    """Minimize the upper envelope of signed lines on both closed intervals."""
    # A linear piece attains its minimum at a boundary. Include intersections
    # with a component's own negative, and both signs of every other line.
    left = Fraction(1, 16)
    right = 1 - left
    candidates = {Fraction(0), left, right, Fraction(1)}
    if not any(a or b for a, b in lines):
        # Pick an interior witness when the entire interval is singular.
        return ((Fraction(0), Fraction(1, 2)),) * 2

    def root(y0, y1):
        if y0 != y1:
            a = Fraction(y0, y0 - y1)
            if 0 <= a <= 1:
                candidates.add(a)

    for start, end in lines:
        root(start, end)
    for (x, y), (u, v) in combinations(lines, 2):
        root(x - u, y - v)
        root(x + u, y + v)

    def norm(a):
        n, d = a.numerator, a.denominator
        return Fraction(max(abs((d - n) * x + n * y) for x, y in lines), d)

    values = [(norm(a), a) for a in candidates]
    return min(values), min(pair for pair in values if left <= pair[1] <= right)


def witness(history, probability, value, point):
    return {
        "history": history,
        "pathProbability": probability,
        "a": point,
        "minimum": value,
    }


def summarize(paths):
    count = interior_count = 0
    total = interior_mass = zero_mass = small_mass = Fraction(0)
    lowest = positive = interior_case = None
    for history, lines, mass, denominator in paths:
        count += 1
        probability = Fraction(mass, denominator)
        total += probability
        (full, a), (restricted, restricted_a) = minima(lines)
        full /= mass
        restricted /= mass
        if lowest is None or full < lowest["minimum"]:
            lowest = witness(history, probability, full, a)
        if full == 0 and 0 < a < 1:
            interior_count += 1
            interior_mass += probability
            if interior_case is None:
                interior_case = witness(history, probability, full, a)
        if restricted == 0:
            zero_mass += probability
        elif positive is None or restricted < positive["minimum"]:
            positive = witness(history, probability, restricted, restricted_a)
        if restricted * 256 <= 1:
            small_mass += probability

    if total != 1:
        raise ArithmeticError("Path probability does not sum to one")
    return {
        "histories": count,
        "probability": total,
        "unrestrictedMinimum": lowest,
        "interiorZero": {
            "count": interior_count,
            "probability": interior_mass,
            "example": interior_case,
        },
        "restricted": {
            "zeroProbability": zero_mass,
            "atMost1Over256Probability": small_mass,
            "smallestPositive": positive,
        },
    }


def condition(steps, twice_rho):
    results = {}
    for modes in ((0,), (1,), (0, 1)):
        views = {}
        for history, weights, denominator in histories(len(modes), steps, twice_rho):
            mass = sum(weights)
            for key, lines in slopes(modes, weights).items():
                views.setdefault(key, []).append((history, lines, mass, denominator))
        results.update({key: summarize(paths) for key, paths in views.items()})
    return results


if __name__ == "__main__":
    report = {
        str(Fraction(rho, 2)): {n: condition(n, rho) for n in range(1, 5)}
        for rho in (0, 1, 2)
    }
    print(json.dumps(report, default=str, separators=(",", ":"), sort_keys=True))
