"""BARBET. Exact correction of a source prior via the upper envelope of 14 plans."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from math import lcm, prod
from typing import NamedTuple

ZERO, ONE = Q(0), Q(1)
ERRORS = (Q(1, 16), Q(1, 8), Q(1, 8))
FEE = Q(1, 64)
BITS = (0, 1)
TABLES = tuple(product(BITS, repeat=2))
ACTIONS = ("source", "A", "B")
PLANS = (("stop", (0,)), ("stop", (1,))) + tuple(product(ACTIONS, TABLES))


def label(i):
    name, bits = PLANS[i]
    return name + "-" + "".join(map(str, bits))


def hit(p, bit):
    return p if bit else 1 - p


def conditional(params, r, errors=ERRORS, fee=FEE):
    """Net reward conditional on a fixed source, integrating each signal."""
    a, b, u, v = params
    commands = (a, b)
    selected = commands[r]
    y = u + (v - u) * selected
    out = [1 - y, y]
    for j, e in enumerate(errors):
        if j == r + 1:
            # This signal reads the same random command that selects the ending.
            prob = selected
            answers = (u, v)
        else:
            # Source or unused command is independent of Y once R is fixed.
            prob = Q(r) if j == 0 else commands[j - 1]
            answers = (y, y)
        for table in TABLES:
            mass = sum(
                hit(prob, x) * hit(answers[x], table[x ^ noise]) * hit(e, noise)
                for x, noise in TABLES
            )
            out.append(mass - fee)
    return tuple(out)


def affine(params, errors=ERRORS, fee=FEE):
    left, right = (conditional(params, r, errors, fee) for r in BITS)
    return tuple((p, q - p) for p, q in zip(left, right, strict=True))


def evaluate(lines, q):
    return tuple(offset + slope * q for offset, slope in lines)


def winner(values):
    return values.index(max(values))


def latent(params, q, errors=ERRORS, fee=FEE):
    """Independent integer expansion over R, A, B, U, V and probe error."""
    probs = (q, *params)
    den = prod(x.denominator for x in probs)
    mass = [(x.denominator - x.numerator, x.numerator) for x in probs]
    noise_den = lcm(*(e.denominator for e in errors))
    noise = [int(e * noise_den) for e in errors]
    base = [0, 0]
    # Device, observed bit, true answer. Only one device can be read.
    joint = [[[0, 0], [0, 0]] for _ in errors]
    for r, a, b, u, v in product(BITS, repeat=5):
        weight = mass[0][r] * mass[1][a] * mass[2][b] * mass[3][u] * mass[4][v]
        if not weight:
            continue
        y = (u, v)[(a, b)[r]]
        base[y] += weight
        for k, true_bit in enumerate((r, a, b)):
            joint[k][true_bit][y] += weight * (noise_den - noise[k])
            joint[k][1 - true_bit][y] += weight * noise[k]
    if sum(base) != den or any(
        sum(map(sum, rows)) != den * noise_den for rows in joint
    ):
        raise ArithmeticError("incomplete latent mass")
    return (
        Q(base[0], den),
        Q(base[1], den),
        *(
            Q(rows[0][x] + rows[1][y], den * noise_den) - fee
            for rows in joint
            for x, y in TABLES
        ),
    )


class Segment(NamedTuple):
    lo: Q
    hi: Q
    left: bool
    right: bool
    plan: int

    def contains(self, q):
        return (self.lo < q or (self.left and q == self.lo)) and (
            q < self.hi or (self.right and q == self.hi)
        )

    def record(self):
        return [self.lo, self.hi, self.left, self.right, label(self.plan)]


def intersections(lines):
    pts = {ZERO, ONE}
    for (p, s), (r, t) in combinations(lines, 2):
        if s != t:
            x = Q(r - p, s - t)
            if ZERO < x < ONE:
                pts.add(x)
    return sorted(pts)


def lookup(regions, q):
    for region in regions:
        if region.contains(q):
            return region.plan
    raise ValueError("outside the prior interval")


def compile_table(lines):
    points = intersections(lines)
    # Treat a crossing as a separate atom before merging, including 0 and 1.
    atoms = []
    tied = 0
    for i, x in enumerate(points):
        if i:
            prev = points[i - 1]
            j = winner(evaluate(lines, (prev + x) / 2))
            atoms.append(Segment(prev, x, False, False, j))
        values = evaluate(lines, x)
        tied += values.count(max(values)) > 1
        atoms.append(Segment(x, x, True, True, winner(values)))
    regions = []
    for atom in atoms:
        if regions and regions[-1].plan == atom.plan:
            prev = regions.pop()
            regions.append(Segment(prev.lo, atom.hi, prev.left, atom.right, atom.plan))
        else:
            regions.append(atom)
    # Each fixed winner set is the intersection of strict/weak half intervals
    # against earlier/later rules. Distinct winners give a matching lower bound.
    if len({t.plan for t in regions}) != len(regions):
        raise ArithmeticError("disconnected affine winner set")
    for atom in atoms:
        q = (atom.lo + atom.hi) / 2
        if [t.plan for t in regions if t.contains(q)] != [atom.plan]:
            raise ArithmeticError("atom coverage or tie failure")
    return regions, {
        "crossings": len(points) - 2,
        "atoms": len(atoms),
        "tied_points": tied,
        "singleton_regions": sum(t.lo == t.hi for t in regions),
    }


def category(regions):
    probes = {PLANS[t.plan][0] for t in regions} - {"stop"}
    interior = bool(probes) and all(
        PLANS[lookup(regions, q)][0] == "stop" for q in (ZERO, ONE)
    )
    kind = (
        "never"
        if not probes
        else "source_only"
        if probes == {"source"}
        else "commands_only"
        if "source" not in probes
        else "mixed"
    )
    return kind, interior


def transition(old, new):
    a, b = PLANS[old][0], PLANS[new][0]
    if old == new:
        return "same_plan"
    if a == b:
        return "stop_bit_change" if a == "stop" else "same_probe_new_table"
    if b == "stop":
        return "drop_probe"
    return "start_probe" if a == "stop" else "switch_probe"


def replay(regions, q):
    # Recompute the selected action and its full response table on every edit.
    original, edited, undo, again = (lookup(regions, t) for t in (q, 1 - q, q, 1 - q))
    if original != undo or edited != again:
        raise ArithmeticError("edit rollback failed")
    return original, edited


def record(params, q, plan, values):
    best = winner(values)
    return {
        "params": params,
        "q": q,
        "old": label(plan),
        "new": label(best),
        "old_net": values[plan],
        "new_net": values[best],
        "loss": values[best] - values[plan],
    }


def classify(params, grid):
    lines = affine(params)
    regions, counts = compile_table(lines)
    kind, interior = category(regions)
    winner_values = {}
    for q in grid:
        observed = latent(params, q)
        if observed != evaluate(lines, q) or winner(observed) != lookup(regions, q):
            raise ArithmeticError("latent expansion mismatch")
        winner_values[q] = observed
    changes = Counter()
    old_loss = ZERO
    example = None
    for q in grid:
        old, new = replay(regions, q)
        vals = winner_values[1 - q]
        if old != winner(winner_values[q]) or new != winner(vals):
            raise ArithmeticError("stale decision on replay")
        changes[transition(old, new)] += 1
        regret = vals[new] - vals[old]
        if regret > old_loss:
            old_loss = regret
            example = record(params, 1 - q, old, vals)
            example["old_q"] = q
    return {
        "params": params,
        "regions": [t.record() for t in regions],
        "kind": kind,
        "interior_only": interior,
        "minimum": len(regions),
        "changes": dict(changes),
        "counts": counts,
    }, example


def invalidations(rows, grid):
    """Construct witnesses that a prior-only table must be versioned."""
    result = {}
    for row in rows:
        params = row["params"]
        a, b, u, v = params
        before = affine(params)
        for q in grid:
            old = winner(evaluate(before, q))
            if "ending" not in result and u != v:
                changed = (a, b, v, u)
                values = latent(changed, q)
                if values[old] < max(values):
                    result["ending"] = {
                        **record(changed, q, old, values),
                        "old_params": params,
                    }
            if "device" not in result and old >= 2:
                which = ACTIONS.index(PLANS[old][0])
                altered = list(ERRORS)
                altered[which] = Q(1, 2)
                values = latent(params, q, altered)
                if values[old] < max(values):
                    result["device"] = {
                        **record(params, q, old, values),
                        "new_errors": altered,
                    }
            if len(result) == 2:
                return result
    raise ArithmeticError("missing versioning witness")


def opportunity(row):
    """Give one exact probe gain and the corresponding endpoint decisions."""
    if row is None:
        return None
    low, high, *_ = next(
        entry for entry in row["regions"] if not entry[-1].startswith("stop")
    )
    examples = []
    for q in (ZERO, (low + high) / 2, ONE):
        values = latent(row["params"], q)
        best = winner(values)
        stop = max(values[:2])
        examples.append(
            {
                "q": q,
                "chosen": label(best),
                "net": values[best],
                "stop": stop,
                "gain": values[best] - stop,
            }
        )
    return {**row, "examples": examples}


def study():
    grid = tuple(Q(k, 32) for k in range(33))
    magnitudes = (1, 2, 4, 6, 7)
    endings = ((0, 8), (8, 0), (1, 6), (5, 2), (3, 3))
    rows = []
    worst = None
    for a, b, (u, v) in product(magnitudes, magnitudes, endings):
        params = tuple(Q(x, 8) for x in (a, b, u, v))
        row, example = classify(params, grid)
        rows.append(row)
        if example is not None and (worst is None or example["loss"] > worst["loss"]):
            worst = example
    counts = Counter()
    changes = Counter()
    for r in rows:
        counts.update(r["counts"])
        changes.update(r["changes"])
    hist = Counter(r["minimum"] for r in rows)
    n = len(rows) * len(grid)
    if sum(changes.values()) != n:
        raise ArithmeticError("incomplete revision audit")
    return {
        "params_order": ["a", "b", "u", "v"],
        "error_order": ACTIONS,
        "errors": ERRORS,
        "fee": FEE,
        "priority": [label(i) for i in range(len(PLANS))],
        "region_columns": [
            "lower",
            "upper",
            "include_lower",
            "include_upper",
            "chosen_rule",
        ],
        "summary": {
            "cases": len(rows),
            "grid_cases": n,
            "line_checks": len(PLANS) * n,
            "restored": n,
            "reapplied": n,
            "counts": dict(counts),
            "minimum_histogram": dict(hist),
            "largest_minimum": max(hist),
            "total_regions": sum(r["minimum"] for r in rows),
            "kind": dict(Counter(r["kind"] for r in rows)),
            "interior_only": sum(r["interior_only"] for r in rows),
            "interior_by_kind": dict(
                Counter(r["kind"] for r in rows if r["interior_only"])
            ),
            "commands_at_every_q": sum(
                r["kind"] == "commands_only"
                and all(not t[-1].startswith("stop") for t in r["regions"])
                for r in rows
            ),
            "changes": dict(changes),
            "changed_plan": n - changes["same_plan"],
            "changed_action": sum(
                changes[k] for k in ("switch_probe", "drop_probe", "start_probe")
            ),
            "new_device_needed": changes["start_probe"] + changes["switch_probe"],
        },
        "witnesses": {
            "max_stale_loss": worst,
            "interior_only": opportunity(
                next((r for r in rows if r["interior_only"]), None)
            ),
            "commands_only": opportunity(
                next((r for r in rows if r["kind"] == "commands_only"), None)
            ),
            "most_regions": next(r for r in rows if r["minimum"] == max(hist)),
            **invalidations(rows, grid),
        },
        "rows": rows,
        "note": "Reduced rational strings. Rule digits give the answer for signal zero then one. Stop has one digit. Strict comparisons with earlier rules and weak comparisons with later rules make each winner set an interval, possibly a singleton. Distinct chosen rules give the minimum count. Interior-only means stop at both endpoints and inspect somewhere inside. Commands-only allows stops but no source probe. A revision updates the prior for the same event. Reuse of an actual observation is allowed only for the same instrument. No unseen reply is supplied. Stale losses are expected net-value losses.",
    }


def main():
    print(
        json.dumps(
            study(), sort_keys=True, allow_nan=False, separators=(",", ":"), default=str
        )
    )


if __name__ == "__main__":
    main()
