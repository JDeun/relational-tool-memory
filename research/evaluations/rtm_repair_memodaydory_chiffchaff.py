"""CHIFFCHAFF. Transfer a learned flip probability across tools.

The posterior of the new tool's current type is computed from both
multinomial histories. The oracle knows the current flip *rate*, not the
realized type. Compare two adjacent training counts on the same passive
and potential paid signals. Only a purchasing rule reads the latter.
Integer totals use common denominators until exact rational reporting.
"""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb

import rtm_repair_memodaydory_firecrest as f
import rtm_repair_memodaydory_nutcracker as n

SIZES = (1, 4, 16, 64)
H8 = (0, 1, 2, 4, 6, 7, 8)
PAIRS = (0, 2)
METRICS = ("net", "paid", "regret", "vsHalf")
EDITS = ("inspection", "answer", "either")
NAMES = ("learned", "half", "retain", "oracle")


def estimate(k, size):
    return F(k + 1, size + 2)


@cache
def binomial(size, h8):
    masses = tuple(
        comb(size, k) * h8**k * (8 - h8) ** (size - k) for k in range(size + 1)
    )
    if sum(masses) != 8**size:
        raise ArithmeticError("bad training distribution")
    return masses


@cache
def edit_indices(size, h8):
    """Fix the edited position by exchangeability, then enumerate other counts.

    The uniform random edit conditioned on total k removes one with
    probability k/n. Verify the equivalent neighboring-count weights.
    """
    train = binomial(size, h8)
    other = binomial(size - 1, h8)
    for k, mass in enumerate(other):
        if train[k] * (size - k) + train[k + 1] * (k + 1) != 8 * size * mass:
            raise ArithmeticError("incorrect random-edit probability")
    return other


@cache
def replay(size):
    """Check every edit direction, undo and reapplication by full recount."""
    rows = []
    for k in range(size):
        rest = [1] * k + [0] * (size - 1 - k)
        for old in (0, 1):
            events = rest + [old]
            count = sum(events)
            rates = []
            for bit in (old, 1 - old, old, 1 - old):
                count += bit - events[-1]
                events[-1] = bit
                rate = estimate(count, size)
                if count != sum(events) or rate != F(sum(events) + 1, len(events) + 2):
                    raise ArithmeticError("training recount disagrees")
                rates.append(rate)
            if rates[:2] != rates[2:] or events[:-1] != rest:
                raise ArithmeticError("edit restoration failed")
            if old == 0:
                rows.append(tuple(rates[:2]))
            elif rows[-1] != tuple(reversed(rates[:2])):
                raise ArithmeticError("asymmetric paired edit")
    return tuple(rows)


def selected(rule, passive, reply):
    action = n.ACTIONS[rule[passive]]
    return len(action) == 2, action[reply] if len(action) == 2 else action[0]


@cache
def changes(q, e, cur, first, second):
    """Conditional change masses scaled by FIRECREST.UNIT."""
    total = [0, 0, 0]
    for i, mass in enumerate(f.integer_laws(q, e)[cur]):
        z, s = divmod(i % 4, 2)
        a, b = selected(first, z, s)
        c, d = selected(second, z, s)
        for j, condition in enumerate((a != c, b != d, (a, b) != (c, d))):
            if condition:
                total[j] += 64 * mass
    return tuple(total)


def distribution(old, fresh):
    a, b = old
    x, y = fresh
    return a * x, b * y, b * x, a * y


def odds(masses, fresh, rate):
    x, y, w, z = masses
    p, d = rate.as_integer_ratio()
    a, b = (d - p) * x + p * w, (d - p) * y + p * z
    return (a, b) if a or b else fresh


def policies(q, e, rates, masses, fresh):
    """Fill an ordered interval when both endpoints choose the same rule.

    Every deterministic rule has an affine unnormalized score in h.
    The optimality region with a fixed lexical tie order is an interval.
    An impossible endpoint has zero joint mass for every action. In that
    case the opposite endpoint determines every feasible interior action.
    """

    def at(i):
        return f.policy(q, e, odds(masses, fresh, rates[i]))

    rules = [None] * len(rates)

    def fill(i, j, left, right):
        if left == right:
            rules[i : j + 1] = [left] * (j - i + 1)
        elif j == i + 1:
            rules[i], rules[j] = left, right
        else:
            k = (i + j) // 2
            mid = at(k)
            fill(i, k, left, mid)
            fill(k, j, mid, right)

    fill(0, len(rates) - 1, at(0), at(-1))
    return rules


def tables(q, e, count, sizes=SIZES, history=8):
    """Integrate histories for fixed true transition 0 and 1 separately."""
    edges = {size: replay(size) for size in sizes}
    rates = sorted(
        {F(h, 8) for h in H8}
        | {v for row in edges.values() for edge in row for v in edge}
    )
    ix = {v: i for i, v in enumerate(rates)}
    neighbors = sorted({(ix[a], ix[b]) for row in edges.values() for a, b in row})
    scores = [[0] * 4 for _ in rates]
    edits = {edge: [0] * 6 for edge in neighbors}
    for old, fresh in product(f.likelihoods(e, history), f.likelihoods(e, count)):
        masses = distribution(old, fresh)
        rules = policies(q, e, rates, masses, fresh)
        # Independently recompute each possible full-recount decision.
        # replay() checks all count edits in both directions. Each such
        # update, undo and reapplication indexes one of these exact rates.
        for rate, rule in zip(rates, rules, strict=True):
            p, d = rate.as_integer_ratio()
            a = ((d - p) * old[0] + p * old[1]) * fresh[0]
            b = ((d - p) * old[1] + p * old[0]) * fresh[1]
            if f.policy(q, e, (a, b) if a or b else fresh) != rule:
                raise ArithmeticError("full-recount policy mismatch")
        unique = {}
        for i, rule in enumerate(rules):
            if rule not in unique:
                a, b = (f.outcome(q, e, k, rule) for k in (0, 1))
                unique[rule] = tuple(
                    masses[j] * a[v] + masses[j + 1] * b[v]
                    for j in (0, 2)
                    for v in (3, 1)
                )
            for j, x in enumerate(unique[rule]):
                scores[i][j] += x
        for edge in neighbors:
            first, second = rules[edge[0]], rules[edge[1]]
            if first == second:
                continue
            a, b = (changes(q, e, k, first, second) for k in (0, 1))
            for j in (0, 2):
                for v in range(3):
                    edits[edge][3 * (j // 2) + v] += (
                        masses[j] * a[v] + masses[j + 1] * b[v]
                    )
    return (
        2 * 256 ** (history + count) * f.UNIT,
        {r: scores[ix[r]] for r in rates},
        {s: [edits[ix[a], ix[b]] for a, b in row] for s, row in edges.items()},
    )


def mix(v, h8):
    k = len(v) // 2
    return tuple((8 - h8) * v[j] + h8 * v[j + k] for j in range(k))


def weighted(rows, weights):
    return tuple(
        sum(a * b for a, b in zip(column, weights, strict=True))
        for column in zip(*rows, strict=True)
    )


def assess(table, size, train8, true8):
    den, scores, edges = table
    observations = [mix(scores[estimate(k, size)], true8) for k in range(size + 1)]
    learned = weighted(observations, binomial(size, train8))
    changes = weighted([mix(v, true8) for v in edges[size]], edit_indices(size, train8))
    values = [tuple(F(x, 8 * den * 8**size) for x in learned)]
    for h in (F(1, 2), F(0), F(true8, 8)):
        values.append(tuple(F(x, 8 * den) for x in mix(scores[h], true8)))
    half, oracle = values[1][0], values[3][0]
    if any(net > oracle for net, _ in values):
        raise ArithmeticError("true-rate upper bound failed")
    return (
        tuple((net, paid, oracle - net, net - half) for net, paid in values),
        tuple(F(x, den * 8**size) for x in changes),
    )


def average(rows):
    return tuple(sum(col) / len(rows) for col in zip(*rows, strict=True))


def summarize(cases):
    controls, edits = zip(*cases, strict=True)
    delta = [v[0][3] for v in controls]
    return {
        "conditions": len(cases),
        "policies": {
            name: dict(zip(METRICS, average(rows), strict=True))
            for name, rows in zip(NAMES, zip(*controls, strict=True), strict=True)
        },
        "edit": dict(zip(EDITS, average(edits), strict=True)),
        "vsHalf": {
            "better": sum(v > 0 for v in delta),
            "tie": delta.count(0),
            "worse": sum(v < 0 for v in delta),
            "meanGain": sum(max(v, F(0)) for v in delta) / len(delta),
            "meanLoss": sum(max(-v, F(0)) for v in delta) / len(delta),
        },
    }


def study():
    summary, by_rate = {}, {}
    for count in PAIRS:
        cache_rows = [tables(q, e, count) for q, e in product(f.Q, f.ERRORS)]
        for size, flipped in product(SIZES, (False, True)):
            key = f"{count}/{size}/" + ("reversed" if flipped else "same")
            all_cases = []
            by_rate[key] = {}
            for h in H8:
                actual = 8 - h if flipped else h
                rows = [assess(t, size, h, actual) for t in cache_rows]
                by_rate[key][str(F(h, 8))] = summarize(rows)
                all_cases.extend(rows)
            summary[key] = summarize(all_cases)
    return {
        "summary": summary,
        "byTrainingRate": by_rate,
        "recountUndoReapply": True,
        "note": (
            "Keys give current audit pairs / training tools / transfer regime. Each training rate "
            "averages 30 equally weighted conditions. Net excludes common calibration costs. "
            "Oracle knows the flip probability, not the realized type. Edit rates compare a uniformly "
            "chosen training report and its reversal on identical potential signals. Other policies "
            "ignore training reports, so their edit rates are zero. Gain and loss average positive "
            "and negative parts after integrating the training count in each condition."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
