"""POLLUX. Exact repair from adaptive reads of equal-size disjoint blocks."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations
from math import factorial
from typing import NamedTuple

import rtm_repair_memodaydory_rigel as r
from rtm_repair_memodaydory_rigel import l, n, s, z


def layouts(bits, width):
    """Group the oldest remaining bit first to remove block permutations."""
    if width < 1 or len(bits) % width:
        raise ValueError("invalid block width")
    if not bits:
        yield ()
        return
    for others in combinations(bits[1:], width - 1):
        block = bits[0] + sum(others)
        remaining = tuple(b for b in bits if not b & block)
        for tail in layouts(remaining, width):
            yield (block, *tail)


class Node(NamedTuple):
    mask: int
    children: dict
    nodes: int


def lookup(tree, y):
    depth = 0
    while isinstance(tree, Node):
        tree = tree.children[y & tree.mask]
        depth += 1
    return tree, depth


def branches(tree):
    return tree.nodes if isinstance(tree, Node) else 0


def make_splits(size, blocks):
    patterns = {b: r.groups([word & b for word in range(size)]) for b in blocks}

    @cache
    def split(pool, block):
        return tuple((k, pool & m) for k, m in patterns[block].items() if pool & m)

    return split


def planner(targets, weights, layout, split):
    homogeneous = r.groups(targets)

    @cache
    def mass(pool):
        if not pool:
            return 0
        first = pool & -pool
        return weights[first.bit_length() - 1] + mass(pool ^ first)

    @cache
    def best(pool):
        # An already read block or one implied by the cell cannot split pool.
        key = targets[(pool & -pool).bit_length() - 1]
        if not pool & ~homogeneous[key]:
            return 0, 0
        winner = None
        for block in layout:
            outcomes = split(pool, block)
            if len(outcomes) < 2:
                continue
            cost = mass(pool)
            worst = 0
            for _, child in outcomes:
                c, d = best(child)
                cost += c
                worst = max(worst, d)
            trial = (cost, worst + 1)
            if winner is None or trial < winner:
                winner = trial
        if winner is None:
            raise ArithmeticError("layout cannot separate words")
        return winner

    @cache
    def smallest(pool, budget):
        # Keep minimum expected cost while minimizing nodes under the
        # *forest's* worst depth. A child may use slack from other roots.
        cost, depth = best(pool)
        if depth > budget:
            raise ArithmeticError("infeasible depth")
        if not depth:
            return targets[(pool & -pool).bit_length() - 1]
        winner = None
        for block in layout:
            outcomes = split(pool, block)
            if len(outcomes) < 2:
                continue
            if any(best(p)[1] >= budget for _, p in outcomes):
                continue
            if mass(pool) + sum(best(p)[0] for _, p in outcomes) != cost:
                continue
            children = {k: smallest(p, budget - 1) for k, p in outcomes}
            nodes = 1 + sum(branches(x) for x in children.values())
            if winner is None or nodes < winner.nodes:
                winner = Node(block, children, nodes)
        if winner is None:
            raise ArithmeticError("lost all optimal choices")
        return winner

    def clear():
        for fn in (best, mass, smallest):
            fn.cache_clear()

    return best, smallest, clear


def solve(labels, weights, layout, split):
    cells = r.groups(labels)
    cost = worst = 0
    plans = {}
    for edit in r.flags(len(labels)):
        best, smallest, clear = planner(
            [labels[y ^ edit] for y in range(len(labels))],
            [weights[y ^ edit] for y in range(len(labels))],
            layout,
            split,
        )
        for pool in cells.values():
            paid, depth = best(pool)
            cost += paid
            worst = max(worst, depth)
        plans[edit] = (smallest, clear)
    nodes = 0
    forest = {}
    for edit, (smallest, clear) in plans.items():
        for cell, pool in cells.items():
            tree = smallest(pool, worst)
            forest[edit, cell] = tree
            nodes += branches(tree)
        clear()
    return (cost, worst, nodes), forest


def verify(labels, weights, width, layout, score, forest):
    bits = r.flags(len(labels))
    paid = worst = total = 0
    for edit in bits:
        for x, weight in enumerate(weights):
            y = x ^ edit
            cell, depth = lookup(forest[edit, labels[y]], y)
            if cell != labels[x]:
                raise ArithmeticError("repair differs from clean replay")
            paid += depth * weight
            total += depth
            worst = max(worst, depth)
    if score != (paid, worst, sum(branches(t) for t in forest.values())):
        raise ArithmeticError("unexpected replay cost")
    mean = Q(paid, len(bits) * sum(weights))
    return {
        "layout": [[i for i, b in enumerate(bits, 1) if b & block] for block in layout],
        "expected_blocks": mean,
        "expected_bits": width * mean,
        "worst_blocks": worst,
        "decision_nodes": score[2],
        "verified": len(bits) * len(labels),
        "unweighted_total_blocks": total,
        "unweighted_total_bits": total * width,
    }


def compare(labels, weights, width):
    bits = r.flags(len(labels))
    if len(labels) != len(weights) or min(weights) <= 0:
        raise ValueError("inconsistent law")
    choices = list(layouts(bits, width))
    k = len(bits) // width
    count = factorial(len(bits)) // (factorial(width) ** k * factorial(k))
    if len(choices) != count:
        raise ArithmeticError("incomplete enumeration")
    split = make_splits(len(labels), {b for item in choices for b in item})
    best = None
    for layout in choices:
        score, forest = solve(labels, weights, layout, split)
        if layout == choices[0]:
            contiguous = verify(labels, weights, width, layout, score, forest)
        if best is None or score < best:
            best = score
            winning = (layout, score, forest)
    split.cache_clear()
    return {
        "width": width,
        "layouts": count,
        "contiguous": contiguous,
        "optimal": verify(labels, weights, width, *winning),
    }


def study():
    book = z.compile_book()
    law = list(l.population(z.RATES, 8))
    weights = [u + d for _, u, d in law]
    if sum(weights) != len(z.RATES) * 2 * n.SCALE**8:
        raise ArithmeticError("mass")
    table = s.make_table(book, z.RATES, 8, 8, True)
    labels = [table.lookup(bits) for bits, _, _ in law]
    return {
        "rows": [compare(labels, weights, width) for width in (1, 2, 4, 8)],
        "ties": "Minimum expected blocks, then worst blocks, then decision nodes, then enumeration order.",
        "units": "One edit, uniform index. Block contents come from the corrupted word. Positions start at oldest=1. Totals count one replay per true word and edit without probability weights.",
        "nodes": "Internal decision nodes across all edit and stored-cell roots. No sharing, no leaves.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))
