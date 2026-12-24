"""Independent integer replay and eight-read expectations for unknown copying."""

from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import prod

import numpy as np
from rtm_repair_memodaytwincache_exact import best

# One site draws a change, two errors and a copy coin. Pad unused draws.
_SCALE = 32**3 * 2
_PATTERNS = ((), (0,), (1,), (0, 0), (0, 1), (1, 1))


def _local(q, e, copies):
    """Enumerate latent bit draws. The two split orders have equal mass."""
    rows = [[0, 0] for _ in _PATTERNS]
    for flip, first, second, copied in product(range(2), repeat=4):
        weight = (
            (q if flip else 32 - q)
            * (e if first else 32 - e)
            * (e if second else 32 - e)
            * (copies if copied else 2 - copies)
        )
        signals = flip ^ first, flip ^ (first if copied else second)
        for k, pattern in enumerate(_PATTERNS):
            if signals[: len(pattern)] == pattern:
                rows[k][flip] += weight
    return tuple((a + b, b) for a, b in rows)


_CELLS = tuple(_local(q, e, r) for r in range(3) for q, e in ((1, 12), (12, 1)))


@cache
def _masses(state):
    """One ordered transcript and a marked site's joint flip mass per cell."""
    sizes = (32 - sum(state), *state)
    result = []
    for table in _CELLS:
        weight = prod(row[0] ** n for row, n in zip(table, sizes, strict=True))
        # Remove one local factor before inserting its marked flip mass.
        marked = tuple(
            weight // den * flip if n and den else 0
            for (den, flip), n in zip(table, sizes, strict=True)
        )
        result.append((weight, *marked))
    return tuple(result)


def _pool(cells):
    return tuple(map(sum, zip(*cells, strict=True)))


def replay(groups):
    """Return P(flip) per site and P(change-dominant) per transcript."""
    x = np.asarray(groups)
    if x.shape[-1:] != (32,) or x.dtype != np.uint8 or np.any(x > 5):
        raise ValueError("Expected 32 unsigned byte codes in 0..5")
    rows = x.reshape(-1, 32)
    counts = np.stack([(rows == k).sum(1) for k in range(1, 6)], 1)
    if np.any(counts @ [1, 1, 2, 2, 2] != 8):
        raise ValueError("Expected exactly eight observations")
    states, idx = np.unique(counts, axis=0, return_inverse=True)
    prob = np.empty((len(states), 6))
    regime = np.empty(len(states))
    for i, state in enumerate(states.tolist()):
        cells = _masses(tuple(state))
        weight, *marked = _pool(cells)
        prob[i] = [v / weight for v in marked]
        regime[i] = sum(cell[0] for cell in cells[1::2]) / weight
    idx = idx.reshape(-1)
    return prob[idx[:, None], rows].reshape(x.shape), regime[idx].reshape(x.shape[:-1])


def _terminal(bits):
    counts = [0] * 5
    for bit in bits:
        action = best(tuple(counts))[1]
        if action:
            counts[action - 1] -= 1
            counts[1 + action + bit] += 1
        else:
            counts[bit] += 1
    return tuple(counts)


def _expectation(paths, r):
    total = changed = split = 0
    hits, losses = [0] * 3, [0] * 3
    for state, count in paths.items():
        cells = _masses(state)
        oracle = _pool(cells[2 * r : 2 * r + 2])
        w = oracle[0]
        if not w:
            continue
        total += count * w
        if state[3]:
            split += count * w
        readers = _pool(cells[:2]), _pool(cells), oracle
        for k, n in enumerate((32 - sum(state), *state), 1):
            if not n:
                continue
            flips = oracle[k]
            for j, reader in enumerate(readers):
                d, h = reader[0], reader[k]
                pick = (2 * h > d) - (2 * h < d)
                if j == 0:
                    first = pick
                elif j == 1 and pick != first:
                    changed += n * count * w
                hits[j] += n * count * (w + pick * (2 * flips - w))
                losses[j] += (
                    n
                    * count
                    * Fraction(flips * (d - h) ** 2 + (w - flips) * h**2, d**2)
                )
    if total != 2 * _SCALE**32:
        raise ArithmeticError("Transcript masses do not sum to one")
    return {
        "sourceHits": [v / (2 * total) for v in hits],
        "brier": [float(v / total) for v in losses],
        "excessBrier": [float((v - losses[2]) / total) for v in losses],
        "changed": changed / total,
        "split": split / total,
    }


def benchmark():
    """Frozen DP, rows rho 0, .5, 1 and readers independent, joint, known rho.

    Hits (half credit on ties) and binary Brier losses sum over 32 sites.
    Excess is relative to known rho. Changed counts hard decision differences
    between independent and joint. Split is the chance of any discordant pair.
    """
    paths = Counter(_terminal(bits) for bits in product(range(2), repeat=8))
    rows = [_expectation(paths, r) for r in range(3)]
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}
