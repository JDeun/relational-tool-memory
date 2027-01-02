"""Plan a depth-two experiment. Current observations enter only via step()."""

from collections import Counter, defaultdict
from typing import NamedTuple


class Decision(NamedTuple):
    survivors: int
    answer: int


class Branch(NamedTuple):
    action: int
    leaves: dict[str, Decision]


class Plan(NamedTuple):
    action: int
    branches: dict[str, Branch]


def _partition(order, replies):
    d = defaultdict(list)
    for w in order:
        d[replies[w]].append(w)
    return d


def _mode(group, labels, weights):
    """Use the first occurrence in a shuffled catalog to break equal masses."""
    masses = Counter()
    for w in group:
        masses[labels[w]] += weights[w]
    label = max(masses, key=masses.get)
    return masses[label], Decision(
        sum(1 << k for k in group), next(w for w in group if labels[w] == label)
    )


def _remaining(groups, weights, labels):
    # Twice the expected surviving cross-label edge mass, times total mass.
    total = 0
    for group in groups.values():
        masses = Counter()
        for w in group:
            masses[labels[w]] += weights[w]
        p = sum(masses.values())
        total += p * (p * p - sum(x * x for x in masses.values()))
    return total


def plan(book, prior, order, rule="adaptive"):
    """Only archived replies, a precomputed belief and a tie order are visible."""
    labels = list(map(tuple, book["labels"]))
    if (
        sorted(order) != list(range(len(labels)))
        or len(prior) != len(labels)
        or any(type(w) != int or w <= 0 for w in prior)
    ):
        raise ValueError("Invalid prior or tie order")
    if rule not in ("adaptive", "fixed", "ec"):
        raise ValueError("Unknown design")
    designs = []
    for i, first in enumerate(book["first"]):
        split = _partition(order, first)
        branch = {}
        fixed = [0] * len(book["second"][i])
        adaptive = 0
        for a, group in split.items():
            options = []
            for j, replies in enumerate(book["second"][i]):
                leaves = _partition(group, replies)
                scored = {b: _mode(idx, labels, prior) for b, idx in leaves.items()}
                value = sum(m for m, _ in scored.values())
                fixed[j] += value
                if rule == "ec":
                    value = -_remaining(leaves, prior, labels)
                choices = Branch(j, {b: dec for b, (_, dec) in scored.items()})
                options.append((value, choices))
            branch[a] = options
            adaptive += max(score for score, _ in options)
        if rule == "fixed":
            j = max(range(len(fixed)), key=fixed.__getitem__)
            designs.append(
                (fixed[j], Plan(i, {a: opts[j][1] for a, opts in branch.items()}))
            )
        else:
            value = -_remaining(split, prior, labels) if rule == "ec" else adaptive
            designs.append(
                (
                    value,
                    Plan(
                        i,
                        {
                            a: max(opts, key=lambda pair: pair[0])[1]
                            for a, opts in branch.items()
                        },
                    ),
                )
            )
    return max(designs, key=lambda pair: pair[0])[1]


def step(design, session):
    left = session.first(design.action)
    branch = design.branches[left]
    right = session.second(branch.action)
    result = branch.leaves[right]
    return [design.action, branch.action, *result], (left, right)


class Ledger:
    """Store observed events separately per stream. Re-read the indexed belief on edits."""

    def __init__(self, design):
        self.design = design
        self.events = {}

    def put(self, key, left, right):
        result = self.design.branches[left].leaves[right]
        self.events[key] = (left, right)
        return result

    def read(self, key):
        left, right = self.events[key]
        edge = self.design.branches[left]
        return self.design.action, edge.action, edge.leaves[right]

    def edit(self, key, right):
        left, previous = self.events[key]
        self.put(key, left, right)
        return previous
