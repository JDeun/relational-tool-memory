"""Finite plans derived only from the stipulated failure rule."""

from itertools import combinations

import numpy as np
from rtm_repair_memodaydory_triple_run import FAULTS, REQUESTS, TESTS

SIZES = (11, 56, 176)
GOALS = ("cause", "relation")


def tables():
    pair = [(1 << i) | (1 << j) for i, j in combinations(range(5), 2)]
    cause = np.asarray(
        [[int(bool(s & (1 << j))) for j in range(10)] for s in FAULTS], dtype=np.int8
    )
    tests = np.asarray(
        [
            [
                int(not any(b and (q & p) == p for b, p in zip(row, pair, strict=True)))
                for q in TESTS
            ]
            for row in cause
        ],
        dtype=np.int8,
    )
    targets = np.column_stack(
        [cause[:, pair.index(q)] ^ cause[:, pair.index(r)] for q, r in REQUESTS]
    )
    return tests, cause, targets


class Cover:
    def __init__(self, probes, targets):
        p, y = np.asarray(probes), np.asarray(targets)
        if (
            p.ndim != 2
            or y.ndim != 2
            or len(p) != len(y)
            or not 1 <= len(p) <= 176
            or not 1 <= p.shape[1] <= 10
            or not y.shape[1]
            or not np.isin(p, (0, 1)).all()
            or not np.isin(y, (0, 1)).all()
        ):
            raise ValueError("Invalid finite problem")
        self.root = (1 << len(p)) - 1
        self.k = p.shape[1]
        self.yes = tuple(
            sum(1 << i for i, x in enumerate(column) if x) for column in p.T
        )
        self.choices = {}
        self.groups = {}
        for i, label in enumerate(y):
            key = tuple(label)
            self.groups[key] = self.groups.get(key, 0) | (1 << i)
        self.equal = [self.groups[tuple(label)] for label in y]
        # A fixed subset must hit every nonempty difference of a pair
        # with distinct requested labels. Zero is an impossibility witness.
        code = p.astype(int) @ (1 << np.arange(self.k))
        self.edges = {
            int(code[i] ^ code[j])
            for i in range(len(p))
            for j in range(i)
            if self.equal[i] != self.equal[j]
        }

    def fixed(self):
        if 0 not in self.edges:
            for size in range(self.k + 1):
                for indices in combinations(range(self.k), size):
                    mask = sum(1 << j for j in indices)
                    if all(mask & edge for edge in self.edges):
                        return indices
        return None

    def best(self, state):
        if not state:
            raise ValueError("Empty hypothesis set")
        if state not in self.choices:
            first = (state & -state).bit_length() - 1
            if state & ~self.equal[first] == 0:
                score = (0, 0, -1)
            else:
                score = (self.k + 1, 0, -1)
                for j, pos in enumerate(self.yes):
                    right = pos & state
                    if right == 0 or right == state:
                        continue
                    a, b = self.best(right), self.best(state ^ right)
                    value = (1 + max(a[0], b[0]), state.bit_count() + a[1] + b[1], j)
                    score = min(score, value)
            self.choices[state] = score
        return self.choices[state]

    def solve(self):
        fixed = self.fixed()
        path = np.full((self.root.bit_count(), self.k), -1, dtype=np.int8)
        subset = np.full(self.k, -1, dtype=np.int8)
        if fixed is None:
            return np.array([-1, -1, -1]), path, subset
        subset[: len(fixed)] = fixed
        depth, total, _ = self.best(self.root)
        for i, row in enumerate(path):
            state = self.root
            for t in range(depth):
                j = self.best(state)[2]
                if j == -1:
                    break
                row[t] = j
                pos = self.yes[j]
                state &= pos if pos & (1 << i) else ~pos
        return np.array([depth, len(fixed), total]), path, subset


def revised(probes, labels, log):
    result = np.full((len(log), labels.shape[1]), -1, dtype=np.int8)
    for i, events in enumerate(log):
        mask = np.ones(len(probes), dtype=bool)
        for k, x in events:
            if k >= 0:
                mask &= probes[:, k] == x
        if mask.any():
            rows = labels[mask]
            keep = (rows == rows[0]).all(axis=0)
            result[i, keep] = rows[0, keep]
    return result
