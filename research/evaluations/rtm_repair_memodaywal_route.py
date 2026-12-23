"""Recover a line of sites and locate a possible change in eight observations."""

import numpy as np

# Lexicographic order by first bit, then cut. A cut at 32 means no switch.
_CUTS = np.arange(32)[None, :] >= np.arange(1, 33)[:, None]
_PATTERNS = np.concatenate((_CUTS, ~_CUTS))


def discover(history):
    """Recover the site order up to reversal from the 31 historical cuts."""
    history = np.asarray(history)
    if history.shape != (31, 32) or not np.isin(history, (0, 1)).all():
        raise ValueError("Expected 31 binary histories over 32 sites")
    distances = np.count_nonzero(history[:, :, None] != history[:, None, :], axis=0)
    endpoint = distances[0].argmax()
    order = distances[endpoint].argsort()
    positions = np.arange(32)
    if not np.array_equal(
        distances[np.ix_(order, order)], np.abs(positions[:, None] - positions)
    ):
        raise ValueError("Historical distances do not form a complete 32-site line")
    return order


def _next(errors, seen, count):
    """Split the remaining cut interval into count + 1 nearly equal parts."""
    best = np.flatnonzero(errors == errors.min())
    first = best[0] // 32
    cuts = best[best // 32 == first] % 32 + 1
    pieces = np.array_split(np.arange(cuts[0], cuts[-1] + 1), count + 1)
    batch = []
    for piece in pieces[:-1]:
        if piece.size:
            i = int(piece[-1])
            if i < 32 and i not in seen:
                batch.append(i)
    for i in range(32):
        if len(batch) == count:
            break
        if i not in seen and i not in batch:
            batch.append(i)
    return batch


def inspect(order, probe, arm):
    """Probe actual site IDs and return changes indexed by site plus the trace."""
    order = np.asarray(order)
    if (
        order.shape != (32,)
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), np.arange(32))
    ):
        raise ValueError("Expected a permutation of the 32 site IDs")
    if arm not in range(5):
        raise ValueError("Unknown inspection arm")

    first = [0, 11, 22] if arm in (0, 3) else [0, 8, 16, 24]
    sizes = (3, 3, 2) if arm in (0, 3) else (4, 4)
    errors = np.zeros(64, dtype=int)
    seen = set()
    trace = []
    for stage, count in enumerate(sizes, 1):
        if arm in (2, 4):
            batch = list(range(16 * (stage - 1), 16 * stage, 4))
        elif stage == 1:
            batch = first
        else:
            batch = _next(errors, seen, count)
        sites = order[batch].tolist()
        replies = np.asarray(probe(sites))
        if replies.shape != (count,) or not np.isin(replies, (0, 1)).all():
            raise ValueError("Expected one binary change per requested site")
        trace.extend((i, bit, stage) for i, bit in zip(sites, replies, strict=True))
        seen.update(batch)
        errors += np.count_nonzero(_PATTERNS[:, batch] != replies, axis=1)

    log = np.asarray(trace, dtype=int)
    decision = np.zeros(32, dtype=np.int8)
    if arm != 4:
        winners = _PATTERNS[errors == errors.min()]
        decision[order] = 2 * winners.sum(axis=0) > len(winners)
    # Even a contradictory response takes priority at its own site.
    decision[log[:, 0]] = log[:, 1]
    return decision, log
