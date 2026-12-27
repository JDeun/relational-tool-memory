"""SHOVELER. Exact independent-event Bayes ceilings for a single request.

Known prior role, sign and rates. The hidden bits are source R, commands
A and B, and finish values F(0) and F(1). A uniform finish function makes
its two values independent fair bits. A symmetric error channel preserves
the uniform marginal of each field. Given the observed bits, the four
clean bits are independent with posterior errors equal to channel errors.

For any fixed action the most accurate answer at each reply is the
more likely bit conditional on that reply. Therefore maximizing over
actions bounds the hits of every computation using just these inputs,
even randomized ones. Discounting paid actions before that maximization
instead bounds expected value. These are population ceilings for this
observation model only. No hidden activations or model results are used.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

BITS = (0, 1)
FIELDS = tuple(product(BITS, repeat=4))
RATES = (0, 1, 2, 4)
SHIFTS = (4, 6)
FLIPS = (1, 6, 10, 15)
NAMES = ("stop", "source", "A", "B")
# Prior times passive times the four conditional field probabilities
# times a potential probe. Passive reports are summed, not averaged.
CHANNEL = 16**7
DEN = CHANNEL * 2 * 2 * len(FIELDS)
PRICE = Q(1, 64)


def weights(prior, passive, drift):
    return tuple(
        (drift if r != prior else 16 - drift) * (6 if passive != r else 10)
        for r in BITS
    )


@cache
def latent(obs, c, f):
    """Clean field assignments and conditional masses in units of 16^-4."""
    rates = (c, c, f, f)
    rows = []
    for clean in FIELDS:
        n = 1
        for x, y, error in zip(clean, obs, rates, strict=True):
            n *= error if x != y else 16 - error
        if n:
            rows.append((clean, n))
    return rows


def enumerate_joint(w, sign, hidden, e):
    """Integer masses indexed by action, reply and answer, including stop."""
    cells = [[[0, 0], [0, 0]] for _ in NAMES]
    for (a, b, lo, hi), mass in hidden:
        for r, wr in enumerate(w):
            if not wr:
                continue
            k = mass * wr
            answer = (lo, hi)[(a, b)[r]] ^ sign
            cells[0][0][answer] += k * 16
            for act, positive in enumerate(
                (16 - e if r else e, 14 if a else 2, 14 if b else 2), 1
            ):
                cells[act][0][answer] += k * (16 - positive)
                cells[act][1][answer] += k * positive
    return cells


def signed(w, sign, obs, c, f, e):
    """Independent factorization of signed answer masses for each reply."""
    p = tuple(16 - c if x else c for x in obs[:2])
    off, on = ((16 - 2 * f) * (1 if x != sign else -1) for x in obs[2:])
    means = [w[r] * ((16 - p[r]) * off + p[r] * on) * 16**2 for r in BITS]
    m0, m1 = means
    out = [(16 * (m0 + m1), 0), ((16 - e) * m0 + e * m1, e * m0 + (16 - e) * m1)]
    for j, pj in enumerate(p):
        # When the measured command is not selected, its signal is
        # conditionally independent of the answer given R.
        out.append(
            tuple(
                w[j] * 16**2 * ((16 - pj) * low * off + pj * high * on)
                + (means[1 - j] // 16) * ((16 - pj) * low + pj * high)
                for low, high in ((14, 2), (2, 14))
            )
        )
    return out


def decisions(w, sign, obs, c, f, e):
    total = sum(w) * 16**5
    tab = signed(w, sign, obs, c, f, e)
    hits = [(total + abs(left) + abs(right)) // 2 for left, right in tab]
    rules = [(int(left > 0), int(right > 0)) for left, right in tab]
    return hits, rules


def pick(hits, total, paid=True, always=False):
    """Stop, source, A, B in tie order. Fees are in units of 1/64 hit."""
    return max(
        range(int(always), 4), key=lambda i: 64 * hits[i] - int(paid and i != 0) * total
    )


def evaluate(cells, action, rule):
    return sum(cells[action][z][rule[z]] for z in BITS)


def verify(cells, hits, rules, total):
    for j, table in enumerate(cells):
        if sum(map(sum, table)) != total or any(
            rules[j][z] != int(pair[1] > pair[0]) for z, pair in enumerate(table)
        ):
            raise ArithmeticError("conditional mass or sign disagreement")
        # Verify optimality against every two-reply binary answer map.
        if hits[j] != max(table[0][x] + table[1][y] for x in BITS for y in BITS):
            raise ArithmeticError("suboptimal answer map")


def report(totals, den):
    result = {}
    for key, (hit, *actions) in totals.items():
        if sum(actions) != den or not 0 <= hit <= den:
            raise ArithmeticError("incorrect normalization")
        result[key] = {
            "hits": Q(hit, den),
            "calls": Q(sum(actions[1:]), den),
            "utility": Q(64 * hit - sum(actions[1:]), 64 * den),
            "actions": dict(zip(NAMES, (Q(x, den) for x in actions), strict=True)),
        }
    return result


def setting(c, f, d, e):
    totals = {}
    selected = {}

    def record(key, action, mass, hit):
        vec = totals.setdefault(key, [0] * 5)
        vec[0] += hit
        vec[action + 1] += mass

    for prior, sign, z, obs in product(BITS, BITS, BITS, FIELDS):
        w = weights(prior, z, d)
        mass = sum(w) * 16**5
        hidden = latent(obs, c, f)
        cells = enumerate_joint(w, sign, hidden, e)
        hits, rules = decisions(w, sign, obs, c, f, e)
        verify(cells, hits, rules, mass)
        choice = pick(hits, mass)
        selected[prior, sign, z, obs] = choice
        for name, action in (
            ("skip", 0),
            ("select", choice),
            ("maxHits", pick(hits, mass, paid=False)),
            ("mandatory", pick(hits, mass, always=True)),
            ("source", 1),
        ):
            record(name, action, mass, hits[action])
        for name, assume in (("wrongDirection", 16 - e), ("assumePositive", 1)):
            estimated, maps = decisions(w, sign, obs, c, f, assume)
            action = pick(estimated, mass)
            record(name, action, mass, evaluate(cells, action, maps[action]))
        # A free R reveal is an additional-information reference.
        for r in BITS:
            fixed = (w[0], 0) if r == 0 else (0, w[1])
            total = w[r] * 16**5
            known, answers = decisions(fixed, sign, obs, c, f, e)
            verify(enumerate_joint(fixed, sign, hidden, e), known, answers, total)
            for key, paid in (("knownR", True), ("knownRMaxHits", False)):
                action = pick(known, total, paid)
                if action == 1:
                    raise ArithmeticError("source is already known")
                record(key, action, total, known[action])
    return totals, selected


def changes(grid, c, f, d, e, clean_c, clean_f):
    """Same hidden event. Repair replaces each affected reading by its clean bit."""
    before = grid[c, f, d, e]
    after = grid[0 if clean_c else c, 0 if clean_f else f, d, e]
    diff = add = drop = 0
    for (prior, sign, z, obs), first in before.items():
        mult = sum(weights(prior, z, d)) * 16
        for values, count in latent(obs, c, f):
            x = (values[:2] if clean_c else obs[:2]) + (
                values[2:] if clean_f else obs[2:]
            )
            second = after[prior, sign, z, x]
            if first != second:
                diff += mult * count
                if first == 0:
                    add += mult * count
                elif second == 0:
                    drop += mult * count
    return diff, add, drop


def study():
    grid = {}
    settings = []
    summary = {}
    den = DEN * len(SHIFTS) * len(FLIPS)
    for c, f in product(RATES, repeat=2):
        sums = {}
        for d, e in product(SHIFTS, FLIPS):
            data, grid[c, f, d, e] = setting(c, f, d, e)
            each = report(data, DEN)
            settings.append({"c": c, "f": f, "d": d, "e": e, "policies": each})
            for key, values in data.items():
                dest = sums.setdefault(key, [0] * 5)
                for j, v in enumerate(values):
                    dest[j] += v
        summary[c, f] = report(sums, den)

    def best(c, f):
        return summary[c, f]["maxHits"]["hits"]

    repairs = []
    for c, f in product(RATES, repeat=2):
        base = best(c, f)
        cmd = best(0, f) - base
        end = best(c, 0) - base
        joint = best(0, 0) - base
        if min(cmd, end, joint) < 0 or joint < max(cmd, end):
            raise ArithmeticError("cleaner evidence should never lower the ceiling")
        row = {
            "c": c,
            "f": f,
            "commandGain": cmd,
            "finishGain": end,
            "bothGain": joint,
            "interaction": joint - cmd - end,
            "changes": {},
        }
        for name, a, b in (
            ("command", True, False),
            ("finish", False, True),
            ("both", True, True),
        ):
            rates = [changes(grid, c, f, d, e, a, b) for d, e in product(SHIFTS, FLIPS)]
            diff, add, drop = (Q(sum(col), den) for col in zip(*rates, strict=True))
            expected = summary[0 if a else c, 0 if b else f]["select"]["calls"]
            if add - drop != expected - summary[c, f]["select"]["calls"]:
                raise ArithmeticError("paired action change disagrees with marginals")
            row["changes"][name] = {
                "different": diff,
                "start": add,
                "stop": drop,
                "netCalls": add - drop,
            }
        repairs.append(row)
    return {
        "note": "c,f,d,e are numerators over 16. c applies to each command, f to each finish endpoint. Rates and prior role/sign are known. Average uniformly over d,e. Each request is independent. Repair changes refer to the cost-optimal policy on the same event. Wrong direction assumes 1-e. AssumePositive uses 1/16. KnownR is a free source reveal.",
        "cost": PRICE,
        "verifiedConditionalTables": len(settings) * 2**3 * len(FIELDS) * 3,
        "perfect": summary[0, 0],
        "summary": {f"{c},{f}": v for (c, f), v in summary.items()},
        "repairs": repairs,
        "settings": settings,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
