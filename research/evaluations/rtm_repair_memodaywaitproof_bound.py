"""Independent bounds on expected waits for eight static, compulsory probes.

Dispatch every common unqueried site at once under cap eight. On each path
this sees a superset of any other schedule's observations after each wait.
Indeed, more observations only shrink the set of compatible paths, so every
site another schedule may send is already known or common in this schedule.
This gives each site an earliest possible round, without optimizing a policy.
"""

from numbers import Integral

import numpy as np

_CAPS = (1, 2, 4, 7, 8)


def _integers(values, shape):
    array = np.asarray(values)
    if array.shape != shape or not (
        array.dtype.kind in "iu"
        or (
            array.dtype.kind == "O"
            and all(
                isinstance(x, Integral) and not isinstance(x, bool) for x in array.flat
            )
        )
    ):
        raise ValueError(f"Expected integers of shape {shape}")
    return array.tolist()


def _layers(paths, known=frozenset(), widths=()):
    """Partition only on the replies to a whole unlimited-capacity batch."""
    if len(known) == 8:
        if len(paths) != 1:
            raise ValueError("Complete replies fail to identify a unique path")
        yield paths[0][1], widths
        return
    common = set.intersection(*(set(row) for row, _ in paths)) - known
    if not common:
        raise ValueError("No guaranteed next probe on an unfinished path")
    batch = sorted(common)
    children = {}
    for row, weight in paths:
        replies = tuple(row[site] for site in batch)
        children.setdefault(replies, []).append((row, weight))
    for child in children.values():
        yield from _layers(child, known | common, widths + (len(batch),))


def _ceil(n, cap):
    return (n + cap - 1) // cap


def check(log, weights, totals):
    """Check integer weighted wait sums in cap order 1, 2, 4, 7, 8.

    Cap one takes eight rounds. At cap seven either all eight sites are
    common initially (two rounds) or every unlimited batch already fits.
    Hence both bounds coincide at caps one, seven and eight. At smaller
    intermediate caps a gap need not imply an error in the optimizer.
    """
    rows = _integers(log, (256, 8, 2))
    mass = list(map(int, _integers(weights, (256,))))
    costs = list(map(int, _integers(totals, (5,))))
    if min(mass) <= 0:
        raise ValueError("Every path must carry positive probability")
    paths = []
    for entries, weight in zip(rows, mass, strict=True):
        row = dict(entries)
        if len(row) != 8 or any(not 0 <= s < 64 or v not in (0, 1) for s, v in entries):
            raise ValueError("Expected eight distinct sites and binary replies")
        paths.append((row, weight))

    layers = list(_layers(paths))
    for i, cap in enumerate(_CAPS):
        lower = upper = 0
        for weight, widths in layers:
            # At the start of round j, all sites in layers j and later still
            # require service. Even perfect foresight cannot beat this bound.
            earliest = max(j + _ceil(sum(widths[j:]), cap) for j in range(len(widths)))
            lower += weight * earliest
            # A feasible schedule splits each layer into fixed chunks and
            # uses replies only after the last chunk of the layer completes.
            upper += weight * sum(_ceil(width, cap) for width in widths)
        if not lower <= costs[i] <= upper:
            raise ValueError(
                f"Cap {cap} wait sum {costs[i]} outside [{lower}, {upper}]"
            )
        for j in range(i):
            # Larger caps can idle. Smaller caps can serialize a larger batch.
            if not costs[i] <= costs[j] <= _ceil(cap, _CAPS[j]) * costs[i]:
                raise ValueError(f"Inconsistent wait sums at caps {_CAPS[j]} and {cap}")
