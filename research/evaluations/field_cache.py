"""Incremental outcome distributions for layered, single-source configuration fields.

Layer zero is the root. A field's four coordinates describe the joint outcomes
for two root assignments. Its coefficients are probabilities over sources in
the preceding layer. Each field's source choice is independent of its ancestors.
"""

from operator import index
from sys import getsizeof

import numpy as np


def _check(rows):
    # The comparisons also reject NaNs and infinite probabilities.
    if not (rows.min() >= 0 and np.max(np.abs(rows.sum(axis=-1) - 1)) <= 1e-10):
        raise ValueError("Expected normalized nonnegative rows")


def _inputs(weights, roots):
    w = np.asarray(weights, dtype=np.float64, order="C")
    x = np.asarray(roots, dtype=np.float64, order="C")
    if w.ndim != 3 or not w.size or w.shape[1] != w.shape[2]:
        raise ValueError("Expected a nonempty array of square weight matrices")
    if x.shape != (w.shape[1], 4):
        raise ValueError("Expected four outcome probabilities per root")
    _check(w)
    _check(x)
    return w, x


def _dense(w, x):
    levels, width, _ = w.shape
    values = np.empty((levels + 1, width, 4), dtype=np.float64)
    values[0] = x
    # Reduce along the parent axis of a C-contiguous tensor in column order.
    # This keeps the order of nonzero additions the same as the sparse path.
    for i, layer in enumerate(w):
        np.sum(layer[:, :, None] * values[i], axis=1, out=values[i + 1])
    return values


def full(weights, roots):
    """Recalculate every node by dense layer operations, including the roots."""
    return _dense(*_inputs(weights, roots))


def _support(row):
    return tuple(np.flatnonzero(row).tolist())


class Cache:
    """Own a single configuration. Treat weights and values as read-only views.

    For transition i, _parents[i][j] lists the active sources of child j.
    Bit j of _reverse[i][k] says that child j uses parent k. These indices
    describe positive weights, never the service's hidden source selections.
    """

    __slots__ = ("_parents", "_reverse", "values", "weights")

    def __init__(self, weights, roots):
        w, x = _inputs(weights, roots)
        self.weights = w.copy()
        self.values = _dense(w, x)
        self._parents = []
        self._reverse = []
        for layer in w:
            parents = [_support(row) for row in layer]
            reverse = [0] * len(layer)
            for j, sources in enumerate(parents):
                for k in sources:
                    reverse[k] |= 1 << j
            self._parents.append(parents)
            self._reverse.append(reverse)

    def replace(self, level, child, row):
        """Replace one row, with one-based level and zero-based child.

        Return counts of evaluated nodes, nonzero edge reads, changed value
        rows, outgoing edge hits before deduplication and membership changes.
        Only changed outputs can affect the next layer. Weight and reverse
        index updates persist even when the output happens to be identical.
        """
        level, child = index(level), index(child)
        levels, width, _ = self.weights.shape
        if not (1 <= level <= levels and 0 <= child < width):
            raise IndexError("Invalid level or child")
        row = np.asarray(row, dtype=np.float64)
        if row.shape != (width,):
            raise ValueError("Expected one coefficient per source")
        _check(row)
        counts = {
            "visited": 0,
            "reads": 0,
            "writes": 0,
            "reverse": 0,
            "index_updates": 0,
        }
        i = level - 1
        if np.array_equal(self.weights[i, child], row):
            return counts
        previous = self._parents[i][child]
        active = _support(row)
        frontier = 1 << child
        if active != previous:
            for k in set(previous).symmetric_difference(active):
                self._reverse[i][k] ^= frontier
                counts["index_updates"] += 1
            self._parents[i][child] = active
        self.weights[i, child] = row

        while frontier:
            following = 0
            before, after = self.values[i], self.values[i + 1]
            while frontier:
                bit = frontier & -frontier
                frontier ^= bit
                j = bit.bit_length() - 1
                sources = self._parents[i][j]
                weights = self.weights[i, j]
                first = sources[0]
                value = weights[first] * before[first]
                for k in sources[1:]:
                    value += weights[k] * before[k]
                counts["visited"] += 1
                counts["reads"] += len(sources)
                if np.array_equal(after[j], value):
                    continue
                after[j] = value
                counts["writes"] += 1
                if i + 1 < levels:
                    children = self._reverse[i + 1][j]
                    counts["reverse"] += children.bit_count()
                    following |= children
            frontier = following
            i += 1
        return counts

    def footprint(self):
        """Estimate retained bytes, counting each reachable Python object once.

        Includes array headers and their owned buffers, both indices and their
        distinct integer objects (including shared small integers once). Excludes
        allocator slack outside objects, code, caller data and temporary arrays.
        """
        seen = set()

        def size(obj):
            if id(obj) in seen:
                return 0
            seen.add(id(obj))
            total = getsizeof(obj)
            if isinstance(obj, (tuple, list)):
                total += sum(size(x) for x in obj)
            return total

        return getsizeof(self) + sum(size(getattr(self, key)) for key in self.__slots__)
