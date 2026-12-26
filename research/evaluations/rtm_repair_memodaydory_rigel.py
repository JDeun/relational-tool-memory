"""RIGEL. Minimum expected external reads to repair a compressed cell."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from typing import NamedTuple

import rtm_repair_memodaydory_sirius as s
from rtm_repair_memodaydory_sirius import l, n, z

ORDERS = ("optimal", "oldest", "newest")


def groups(labels):
    # The bit at offset y denotes a possible stored word y.
    cells = defaultdict(int)
    for word, cell in enumerate(labels):
        cells[cell] |= 1 << word
    return cells


def flags(size):
    if size < 2 or size & (size - 1):
        raise ValueError("one label per binary word required")
    return tuple(1 << k for k in reversed(range(size.bit_length() - 1)))


class Tree(NamedTuple):
    cost: int
    worst: int
    nodes: int
    flag: int
    cell: int | None
    children: tuple

    def lookup(self, stored):
        current = self
        count = 0
        while current.flag:
            count += 1
            current = current.children[bool(stored & current.flag)]
        return current.cell, count


def forest(known, targets, weights, order):
    """Build one tree per known cell. Word indices run from 00...0 to 11...1."""
    words = len(known)
    if len(targets) != words or len(weights) != words or min(weights) <= 0:
        raise ValueError("need positive masses on the same support")
    if order not in ORDERS:
        raise ValueError(order)
    cuts = {
        mask: sum(1 << y for y in range(words) if y & mask) for mask in flags(words)
    }
    if order == "newest":
        cuts = dict(reversed(cuts.items()))
    homogeneous = groups(targets)

    @cache
    def mass(pool):
        if not pool:
            return 0
        first = pool & -pool
        return weights[first.bit_length() - 1] + mass(pool ^ first)

    @cache
    def best(pool):
        # Any completion with this label can stop with no further reads.
        label = targets[(pool & -pool).bit_length() - 1]
        if not pool & ~homogeneous[label]:
            return Tree(0, 0, 0, 0, label, ())
        # Integer path costs: each surviving word is charged exactly once
        # at the split, then only in its own child. Skip forced bits.
        winner = None
        for mask, ones in cuts.items():
            high = pool & ones
            if high == 0 or high == pool:
                continue
            a, b = best(pool ^ high), best(high)
            trial = Tree(
                mass(pool) + a.cost + b.cost,
                1 + max(a.worst, b.worst),
                1 + a.nodes + b.nodes,
                mask,
                None,
                (a, b),
            )
            if winner is None or trial[:3] < winner[:3]:
                winner = trial
            if order != "optimal":
                break
        if winner is None:
            raise ArithmeticError("no discriminating position")
        return winner

    result = {key: best(pool) for key, pool in groups(known).items()}
    best.cache_clear()
    mass.cache_clear()
    return result


def evaluate(labels, true_mass, order):
    """For each edit, only the stored cell and the edit index are free."""
    edits = flags(len(labels))
    costs = []
    depths = defaultdict(int)
    nodes = 0
    for edit in edits:
        # Inputs are indexed by stored y. Weight by the law of x=y XOR edit.
        targets = [labels[y ^ edit] for y in range(len(labels))]
        weights = [true_mass[y ^ edit] for y in range(len(labels))]
        roots = forest(labels, targets, weights, order)
        cost = sum(root.cost for root in roots.values())
        nodes += sum(root.nodes for root in roots.values())
        paid = worst = 0
        for x, weight in enumerate(true_mass):
            y = x ^ edit
            cell, reads = roots[labels[y]].lookup(y)
            if cell != labels[x]:
                raise ArithmeticError("corrected cell differs from replay")
            paid += weight * reads
            depths[reads] += weight
            worst = max(worst, reads)
        if paid != cost or worst != max(root.worst for root in roots.values()):
            raise ArithmeticError("tree cost differs from replay")
        costs.append(cost)
    total = sum(true_mass) * len(edits)
    if sum(depths.values()) != total:
        raise ArithmeticError("lost probability")
    return {
        "expected_reads": Q(sum(costs), total),
        "worst_reads": max(depths),
        "decision_nodes": nodes,
        "no_reads": Q(depths[0], total),
        "by_position": [Q(c, sum(true_mass)) for c in costs],
        "verified": len(edits) * len(labels),
    }


def study():
    book = z.compile_book()
    law = list(l.population(z.RATES, 8))
    weights = [u + d for _, u, d in law]
    if sum(weights) != 2 * len(z.RATES) * n.SCALE**8:
        raise ArithmeticError("unexpected population mass")
    rows = []
    for limit in l.SIZES:
        table = s.make_table(book, z.RATES, 8, limit, True)
        labels = [table.lookup(bits) for bits, _, _ in law]
        methods = {k: evaluate(labels, weights, k) for k in ORDERS}
        for other in ("oldest", "newest"):
            if any(
                x > y
                for x, y in zip(
                    methods["optimal"]["by_position"],
                    methods[other]["by_position"],
                    strict=True,
                )
            ):
                raise ArithmeticError("fixed order beats dynamic program")
        rows.append({"limit": limit, **methods})
    return {
        "rows": rows,
        "cost": "One uniformly chosen edit. True corrected word sets mass. Each probe reads one stored bit. Skip forced bits.",
        "nodes": "Internal nodes summed over edit positions and stored cells, excluding routing and leaves.",
        "ties": "Lowest expected reads, then worst depth, then nodes, then oldest first. Positions start at the oldest.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))
