"""Bit-set relation decisions under explicit competing hypotheses."""

from itertools import combinations

import numpy as np

METHODS = ("adaptive", "fixed", "greedy", "balanced")


def plus(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


class Plan:
    def __init__(self, probes, targets):
        p, t = np.asarray(probes), np.asarray(targets)
        if (
            p.ndim != 2
            or t.ndim != 2
            or len(p) != len(t)
            or not 1 <= len(p) <= 11
            or not 1 <= p.shape[1] <= 10
            or not t.shape[1]
            or not np.isin(p, [0, 1]).all()
            or not np.isin(t, [0, 1]).all()
        ):
            raise ValueError("Expected binary hypothesis tables")
        self.root = (1 << len(p)) - 1

        def encode(x):
            return tuple(sum(1 << i for i, k in enumerate(col) if k) for col in x.T)

        self.yes = encode(p)
        self.goal = encode(t)
        self.actions = range(len(self.yes))
        self.memo = {}
        self.static = {}

    def restrict(self, mask, k, bit):
        if k not in self.actions or bit not in (0, 1):
            raise ValueError("Invalid evidence")
        return mask & (self.yes[k] if bit else ~self.yes[k])

    def read(self, mask):
        if not mask:
            return (-1,) * len(self.goal)
        return tuple(
            0 if mask & g == 0 else 1 if mask & g == mask else -1 for g in self.goal
        )

    def leaf(self, mask):
        n = mask.bit_count()
        return n * sum(x >= 0 for x in self.read(mask)), int(n == 1), int(n > 0)

    def splits(self, mask):
        for k in self.actions:
            x = mask & self.yes[k]
            if 0 < x < mask:
                yield k, mask ^ x, x

    def search(self, mask, left):
        key = mask, left
        if key not in self.memo:
            best = self.leaf(mask)
            first = None
            if left:
                for k, u, v in self.splits(mask):
                    score = plus(
                        self.search(u, left - 1)[0], self.search(v, left - 1)[0]
                    )
                    if score > best:
                        best = score
                        first = k
            self.memo[key] = best, first
        return self.memo[key]

    def fixed(self, budget):
        if budget not in self.static:
            best = None
            chosen = ()
            for subset in combinations(self.actions, min(budget, len(self.actions))):
                groups = [self.root]
                for k in subset:
                    groups = [
                        part
                        for m in groups
                        for part in (m & self.yes[k], m & ~self.yes[k])
                        if part
                    ]
                result = (0, 0, 0)
                for m in groups:
                    result = plus(result, self.leaf(m))
                if best is None or result > best:
                    chosen = subset
                    best = result
            self.static[budget] = best, chosen
        return self.static[budget]

    def diagnose(self, method, budget, reply):
        if method not in METHODS or type(budget) is not int or not 0 <= budget <= 4:
            raise ValueError("Unknown method or budget")
        mask = self.root
        trace = []
        for step in range(budget):
            if method == "fixed":
                suffix = self.fixed(budget)[1][step:]
                if not any(k in suffix for k, _, _ in self.splits(mask)):
                    break
                k = suffix[0]
            elif method == "balanced":
                split = min(
                    (
                        (abs(u.bit_count() - v.bit_count()), k)
                        for k, u, v in self.splits(mask)
                    ),
                    default=None,
                )
                if split is None:
                    break
                k = split[1]
            else:
                _, k = self.search(mask, 1 if method == "greedy" else budget - step)
                if k is None:
                    break
            bit = reply(k)
            mask = self.restrict(mask, k, bit)
            trace.append((k, bit))
        return trace, mask, self.read(mask)
