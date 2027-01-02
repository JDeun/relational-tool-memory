"""Exact two-probe joint prediction limits for the overlapping-window catalog."""

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

_SPLITS = {"train": (0, 1, 4, 7), "A": (2, 6), "B": (3, 5)}
_INITIAL = {"train": (0, 2, 5, 7), "A": (1, 6), "B": (3, 4)}
_USUAL = (128, 64, 64, 64, 64, 64, 0)
_SHIFTED = (32, 144, 144, 32, 32, 16, 48)
_PROBES = range(14)


def _check(ok, field):
    if not ok:
        raise ValueError(f"invalid overlap {field}")


def _window(start):
    # Entries are source locations. A detached array has no such locations.
    return range(10)[start : start + 4] if start < 7 else (None,) * 4


def _expected(world):
    hits, labels = [], []
    for start in divmod(world, 8):
        locations = _window(start)
        labels.append(int(4 in locations))
        for i in range(7):
            j = 1 if i == 4 else 0
            hits.append(int(locations[j] == i + j))
    return hits, labels


def _validate(rows):
    _check(type(rows) is list and len(rows) == 64, "world count")
    outcomes = []
    for world, row in enumerate(rows):
        _check(type(row) is dict, "world")
        hits, labels = _expected(world)
        for key, expected in (("hits", hits), ("labels", labels)):
            values = row.get(key)
            _check(
                type(values) is list
                and values == expected
                and all(type(v) is int for v in values),
                f"{key} for world {world}",
            )
        outcomes.append((hits, 2 * labels[0] + labels[1]))
    return outcomes


def _prior(tag, old):
    left, right = divmod(old, 8)
    step = 2 if tag == "A" else 1
    moved_left, moved_right = (7 if s == 7 else (s + step) % 7 for s in (left, right))
    events = (
        (left, right),
        (7, right),
        (left, 7),
        (moved_left, right),
        (left, moved_right),
        (moved_left, moved_right),
        (7, 7),
    )
    mass = [1] * 64
    weights = _SHIFTED if tag == "B" else _USUAL
    for (l, r), weight in zip(events, weights, strict=True):
        # Detaching a copy and moving a copy can coincide with staying.
        mass[l * 8 + r] += weight
    _check(sum(mass) == 512, "transition mass")
    return mass


def _partition(outcomes, probes):
    cells = {}
    for world, (hits, _) in enumerate(outcomes):
        signature = tuple(hits[p] for p in probes)
        cells.setdefault(signature, []).append(world)
    return cells


def _partitions(outcomes):
    return {
        probes: _partition(outcomes, probes)
        for depth in range(3)
        for probes in combinations(_PROBES, depth)
    }


def _limits(partitions, labels, weights):
    """Summarize each unordered pair once, considering both probe orders."""
    totals = [0, 0, 0]
    best = [[0, 0] for _ in _PROBES]
    for probes, cells in partitions.items():
        values = {}
        for pattern, worlds in cells.items():
            counts = Counter()
            for w in worlds:
                counts[labels[w]] += weights[w]
            values[pattern] = max(counts.values())
        depth = len(probes)
        totals[depth] = max(totals[depth], sum(values.values()))
        if depth == 2:
            for position, first in enumerate(probes):
                # Project the pair partition onto either possible first probe.
                # Its two replies may select different second probes.
                for bit in (0, 1):
                    score = sum(
                        value
                        for reply, value in values.items()
                        if reply[position] == bit
                    )
                    best[first][bit] = max(best[first][bit], score)
    return [*totals, max(map(sum, best))]


def _summarize(outcomes, priors):
    partitions = _partitions(outcomes)
    labels = [label for _, label in outcomes]
    per_old = {}
    histogram = [0] * 4
    for old, weights in priors.items():
        for label, weight in zip(labels, weights, strict=True):
            histogram[label] += weight
        per_old[str(old)] = _limits(partitions, labels, weights)
    none, one, fixed, adaptive = map(sum, zip(*per_old.values(), strict=True))
    return {
        "mass": sum(histogram),
        "joint_hist": histogram,
        "none": none,
        "one": one,
        "fixed": fixed,
        "adaptive": adaptive,
        "per_old": per_old,
    }


def verify(catalog, *, initial=False):
    """Reconstruct the panel and optimize joint hits given each historical state."""
    _check(type(catalog) is dict and set(catalog) == set(_SPLITS), "catalog")
    outcomes = {tag: _validate(catalog[tag]) for tag in _SPLITS}
    uniform = _summarize(outcomes["train"], {"uniform": [1] * 64})
    # With balanced target bits, a probe resolves one extra position out of
    # eight on one side. A probe on each side attains the two-probe bound.
    half = 8 // 2
    _check(uniform["joint_hist"] == [half**2] * 4, "uniform balance")
    _check(
        uniform["per_old"]["uniform"]
        == [half**2, half * (half + 1), (half + 1) ** 2, (half + 1) ** 2],
        "uniform probe ceilings",
    )
    result = {"uniform": uniform}
    for tag, residues in (_INITIAL if initial else _SPLITS).items():
        priors = {
            old: _prior(tag, old)
            for old in range(64)
            if (old % 8 - old // 8) % 8 in residues
        }
        result[tag] = _summarize(outcomes[tag], priors)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2 and sys.argv[2:] != ["--initial"]:
        raise ValueError("expected catalog.json")
    result = verify(
        json.loads(Path(sys.argv[1]).read_bytes()), initial=len(sys.argv) == 3
    )
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
