"""WINDWARD. Exact one-audit utility for joint and factored response laws."""

import json
from collections import Counter
from fractions import Fraction
from itertools import product
from math import lcm
from typing import NamedTuple

GRID = tuple(product(range(1, 8), repeat=2))
HISTORIES = 2**8
BASE = 2 * 2 * 3 * 4 * 4**8 * 8  # B, R, T, F, observations, audit


def ratio(a, b):
    return str(Fraction(a, b))


def likelihood(record, initial, reply, onset):
    """Ordinary C,S data do not distinguish the two physical causes."""
    weight = 1
    for t, (c, s) in enumerate(record):
        observed = initial ^ int(t >= onset)
        weight *= (3 if observed == c else 1) * (3 if observed ^ reply == s else 1)
    return weight


def channels(record, p):
    """Unnormalized masses in G3,R order and separate F masses for cause ranking."""
    branches = [[0] * 4 for _ in range(7)]
    causes = [[0] * 2 for _ in range(7)]
    for b, r, t in product((0, 1), (0, 1), (1, 2, 3)):
        observed = likelihood(record, b, r, t)
        for f, prior in enumerate((4 - p, p)):
            state = 2 * (b ^ f) + r
            weight = observed * prior
            branches[0][state] += 8 * weight
            causes[0][f] += 8 * weight
            for k, d in product((1, 2, 3), (0, 1)):
                actual = b ^ (f & int(k >= t))
                mass = (7 if d == actual else 1) * weight
                i = 2 * k - 1 + d
                branches[i][state] += mass
                causes[i][f] += mass
    for k in (1, 3, 5):
        for bank in (branches, causes):
            if [a + b for a, b in zip(bank[k], bank[k + 1])] != bank[0]:
                raise ArithmeticError("Nonconserving audit")
    return branches, causes


def responses(a, b):
    """P(answer=1 | G3,R) * 64 in 00,01,10,11 order."""
    odd = a * (8 - b) + (8 - a) * b
    return odd, odd + a * b, 64 - odd, 64 - odd + (8 - a) * b


def factor(row):
    """Marginal products in units of the squared branch mass."""
    x, y, z, w = row
    return ((x + y) * (x + z), (x + y) * (y + w), (z + w) * (x + z), (z + w) * (y + w))


def dots(rows, prob):
    a, b, c, d = prob
    return [a * x + b * y + c * z + d * w for x, y, z, w in rows]


def scores(hits, cost):
    return (hits[0], *(hits[i] + hits[i + 1] - cost for i in (1, 3, 5)))


def opt(values, start=0):
    best = max(values[start:])
    return tuple(k for k in range(start, 4) if values[k] == best)


class Plan(NamedTuple):
    net: tuple
    choices: tuple
    true_net: tuple
    ties: tuple


class Policy:
    def __init__(self, rows):
        self.rows = rows
        self.masses = list(map(sum, rows))
        self.mass = self.masses[0]
        self.scale = lcm(*self.masses)
        # A common scale lets us sum conditional marginal-product scores using
        # the *true* audit branch probabilities, all with integer arithmetic.
        self.products = [
            [v * (self.scale // size) for v in factor(row)]
            for row, size in zip(rows, self.masses)
        ]

    def decide(self, prob):
        y = dots(self.rows, prob)
        u = dots(self.products, prob)
        exact, proxy, actual, tied, ptied = [], [], [], [], []
        for m, one, approx in zip(self.masses, y, u):
            zero = 64 * m - one
            other = 64 * m * self.scale - approx
            exact.append(max(one, zero))
            proxy.append(max(approx, other))
            actual.append(one if approx > other else zero)
            tied.append(m if one == zero else 0)
            ptied.append(m if approx == other else 0)
        cost = 2 * self.mass
        v = scores(exact, cost)
        e = scores(proxy, cost * self.scale)
        return (
            Plan(v, opt(v), v, scores(tied, 0)),
            Plan(e, opt(e), scores(actual, cost), scores(ptied, 0)),
        )


def tag(indices):
    return "".join(map(str, indices))


def witness(record, a, b, cf, m, v, law, approx, i):
    return {
        "cs": ["".join(str(r[t]) for r in record) for t in (0, 1)],
        "ab": [a, b],
        "causeForced": cf,
        "trueNet": [ratio(x, 64 * m) for x in v],
        "productEstimate": [ratio(x, 64 * m * law.scale) for x in approx.net],
        "productAction": i,
        "realizedNet": ratio(approx.true_net[i], 64 * m),
    }


def compare(p):
    sums = Counter(auditReadLoss=0, stopReadLoss=0)
    check_by_input = {"exact": Counter(), "product": Counter()}
    events = Counter()
    histories = Counter()
    masks = {label: Counter() for label in ("exact", "product", "causeForced")}
    examples = {}
    for record in product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=4):
        rows, causes = channels(record, p)
        law = Policy(rows)
        m = law.mass
        cf = opt(scores(list(map(max, causes)), 0), 1)
        masks["causeForced"][tag(cf)] += m * len(GRID)
        always, optional = [0] * 4, [0] * 4
        unique = {}
        any_stop, any_check = False, False
        common = {1, 2, 3}
        for a, b in GRID:
            joint, approx = law.decide(responses(a, b))
            v = joint.net
            j = joint.choices[0]
            i = approx.choices[0]
            best = v[j]
            sel = best - v[i]
            read = v[i] - approx.true_net[i]
            if sel < 0 or read < 0:
                raise ArithmeticError("Negative regret")
            sums["optimal"] += best
            sums["product"] += approx.true_net[i]
            sums["selectionLoss"] += sel
            sums["auditReadLoss" if i else "stopReadLoss"] += read
            sums["stop"] += v[0]
            for k in (1, 2, 3):
                sums[f"force{k}"] += v[k]
                sums[f"allow{k}"] += max(v[0], v[k])
                always[k] += v[k]
                optional[k] += max(v[0], v[k])
            always[0] += v[0]
            for label, plan in (("exact", joint), ("product", approx)):
                chosen = plan.choices[0]
                masks[label][tag(plan.choices)] += m
                events[label + "Check"] += m * bool(chosen)
                check_by_input[label][a, b] += m * bool(chosen)
                events[label + "ActionTie"] += m * (len(plan.choices) > 1)
                events[label + "AnswerTie"] += plan.ties[chosen]
                events[label + "PreAuditTie"] += plan.ties[0]
            events["differentAction"] += m * (i != j)
            events["strictSelectionLoss"] += m * (sel > 0)
            events["strictReadLoss"] += m * (read > 0)
            events["strictLossLastOnly"] += m * (best > max(v[0], v[3]))
            disjoint = not set(opt(v, 1)).intersection(cf)
            events["disjointForcedCauseAnswer"] += m * disjoint
            events["checkAndDisjoint"] += m * (bool(j) and disjoint)
            if 0 not in joint.choices:
                common.intersection_update(joint.choices)
                any_check = True
            any_stop |= joint.choices == (0,)

            if len(joint.choices) == 1:
                unique.setdefault(j, (a, b))
                if f"only{j}" not in examples:
                    examples[f"only{j}"] = witness(
                        record, a, b, cf, m, v, law, approx, i
                    )
            for flag, key in (
                (sel, "selectionLoss"),
                (read and not i, "stopReadLoss"),
                (read and i, "auditReadLoss"),
                (j and disjoint, "disjoint"),
                (best > max(v[0], v[3]), "lastInsufficient"),
            ):
                if flag and key not in examples:
                    examples[key] = witness(record, a, b, cf, m, v, law, approx, i)

        sums["historyAction"] += max(always)
        sums["historyTimeOptional"] += max(optional)
        histories["requiresCheckAndStop"] += m * (any_stop and any_check)
        histories["noCommonOptionalTime"] += m * (not common)
        for key, ids in (
            ("strictSwitch", sorted(unique)),
            ("strictTimeSwitch", sorted(k for k in unique if k)),
        ):
            if len(ids) >= 2 and key not in examples:
                examples[key] = {
                    "recordCS": record,
                    "onlyOptimumAndAB": [[k, *unique[k]] for k in ids],
                }

    size = BASE * len(GRID)
    if not all(sum(hist.values()) == size for hist in masks.values()):
        raise ArithmeticError("Record law")
    if sums["optimal"] - sums["product"] != sum(
        sums[k] for k in ("selectionLoss", "auditReadLoss", "stopReadLoss")
    ):
        raise ArithmeticError("Regret decomposition")
    if not (
        sums["optimal"]
        >= sums["historyTimeOptional"]
        >= max(sums[f"allow{k}"] for k in (1, 2, 3))
    ):
        raise ArithmeticError("Optional policy ordering")
    for style, key in (("exact", "optimal"), ("product", "product")):
        if sum(check_by_input[style].values()) != events[style + "Check"]:
            raise ArithmeticError("Input mass")
        sums[style + "Accuracy"] = sums[key] + 2 * events[style + "Check"]
    return {
        "p": ratio(p, 4),
        "expected": {k: ratio(v, 64 * size) for k, v in sums.items()},
        "masses": {k: ratio(v, size) for k, v in events.items()},
        "historyMasses": {k: ratio(v, BASE) for k, v in histories.items()},
        "checkRateByAB": {
            label: [
                [ratio(counts[a, b], BASE) for b in range(1, 8)] for a in range(1, 8)
            ]
            for label, counts in check_by_input.items()
        },
        "optimalSets": {
            k: {tag: ratio(x, size) for tag, x in vals.items()}
            for k, vals in masks.items()
        },
        "examples": examples,
    }


def run():
    return {
        "experiment": "WINDWARD",
        "histories": HISTORIES,
        "grid": len(GRID),
        "choices": ["stop", "audit1", "audit2", "audit3"],
        "rows": [compare(p) for p in (1, 2, 3)],
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
