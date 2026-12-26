"""R9127. Audit the WAL probe schedules from binary transcripts alone.

An integer mask represents a full hypothesis with bit zero at the first
rank. The audit constructs prefix-dependent dispatches without consulting
the actual site changes. Only a separate check of the replies uses them.
"""

import numpy as np

_ALL = (1 << 32) - 1
# Starts at zero and flips after the first t ranks, then its complement.
_MODELS = tuple(
    ((_ALL if start == 0 else 0) ^ ((1 << t) - 1), start, t)
    for start in (0, 1)
    for t in range(1, 33)
)


def _best(asked, positive):
    costs = [((pattern ^ positive) & asked).bit_count() for pattern, _, _ in _MODELS]
    least = min(costs)
    return [h for h, c in zip(_MODELS, costs, strict=True) if c == least]


def _cuts(asked, positive, count):
    winners = _best(asked, positive)
    # Lexicographic tie-breaking is only for choosing the next probes.
    _, start, low = winners[0]
    high = max(t for _, s, t in winners if s == start)
    length = high - low + 1
    parts = min(length, count + 1)
    size, extra = divmod(length, parts)
    batch = []
    for j in range(1, parts):
        end = low - 1 + j * size + min(j, extra)
        if not asked & (1 << end):
            batch.append(end)
    for rank in range(32):
        if len(batch) == count:
            break
        if not asked & (1 << rank) and rank not in batch:
            batch.append(rank)
    return batch


def _tables():
    """Index all terminal decisions by the eight replies, first reply in bit 0."""
    ranks = np.empty((5, 256, 8), dtype=int)
    stages = np.empty_like(ranks)
    choices = np.empty((5, 256, 32), dtype=int)

    def grow(arm, offset, code, asked, positive, stage):
        if offset == 8:
            prediction = positive
            if arm != 4:
                # Vote across BOTH initial polarities. Ties retain the past.
                winners = _best(asked, positive)
                for i in range(32):
                    bit = 1 << i
                    votes = sum(bool(h & bit) for h, _, _ in winners)
                    if not asked & bit and 2 * votes > len(winners):
                        prediction |= bit
            choices[arm, code] = [(prediction >> i) & 1 for i in range(32)]
            return

        if arm in (2, 4):
            batch = list(range(4 * offset, 4 * offset + 16, 4))
        elif offset == 0:
            batch = [0, 8, 16, 24] if arm == 1 else [0, 11, 22]
        else:
            batch = _cuts(asked, positive, {3: 3, 4: 4, 6: 2}[offset])
        end = offset + len(batch)
        # All possible continuations of this response prefix get the exact
        # same batch, before any reply from this stage can be used.
        group = (arm, slice(code, None, 1 << offset), slice(offset, end))
        ranks[group] = batch
        stages[group] = stage
        mask = sum(1 << i for i in batch)
        for reply in range(1 << len(batch)):
            on = sum(1 << rank for j, rank in enumerate(batch) if reply & (1 << j))
            grow(
                arm,
                end,
                code | (reply << offset),
                asked | mask,
                positive | on,
                stage + 1,
            )

    for arm in range(5):
        grow(arm, 0, 0, 0, 0, 1)
    return ranks, stages, choices


def _array(raw, key, shape, binary=True):
    x = np.asarray(raw[key])
    if x.shape != shape or x.dtype.kind not in ("biu" if binary else "iu"):
        raise ValueError(f"Invalid {key} array")
    if binary and not np.isin(x, (0, 1)).all():
        raise ValueError(f"Expected binary {key}")
    return x


def audit(raw, previous):
    """Check all 8 x 3 x 64 episodes and five policies in recovered rank order."""
    equal = np.testing.assert_array_equal
    past = _array(raw, "past", (32,))
    equal(past, previous["direction"][0, 0, ::2] > 0)
    order = _array(raw, "order", (8, 32), binary=False).astype(np.intp)
    history = _array(raw, "history", (8, 31, 32))
    equal(np.sort(order, axis=1), np.tile(np.arange(32), (8, 1)))
    # A correct order or its reversal places one boundary in every row and
    # one row at every boundary. This identifies all adjacent site pairs.
    line = np.take_along_axis(history, order[:, None, :], axis=-1)
    flips = line[..., :-1] != line[..., 1:]
    if not (np.all(flips.sum(1) == 1) and np.all(flips.sum(2) == 1)):
        raise ValueError("Recovered order contradicts the complete boundary history")

    episodes = (8, 3, 64)
    changes = _array(raw, "change", (*episodes, 32))
    observed = _array(raw, "observed", (*episodes, 32))
    if not np.all(observed != past):
        raise ValueError("Pinned snapshot must retain all inverted actions")
    decision = _array(raw, "decision", (*episodes, 5, 32))
    log = _array(raw, "log", (*episodes, 5, 8, 3), binary=False)
    sites, replies, stages = np.moveaxis(log, -1, 0)
    if np.any(sites < 0) or np.any(sites >= 32):
        raise ValueError("Probe outside the policy table")
    sites = sites.astype(np.intp)
    expected = np.take_along_axis(changes[..., None, :], sites, axis=-1)
    expected[..., 3, :] = np.take_along_axis(
        observed != past, sites[..., 3, :], axis=-1
    )
    equal(replies, expected)

    rank_table, stage_table, decisions = _tables()
    code = replies.astype(np.intp) @ (1 << np.arange(8))
    index = (np.arange(5), code)
    equal(stages, stage_table[index])
    equal(sites, order[np.arange(8)[:, None, None, None, None], rank_table[index]])
    equal(
        np.take_along_axis(decision, order[:, None, None, None, :], axis=-1),
        decisions[index],
    )
