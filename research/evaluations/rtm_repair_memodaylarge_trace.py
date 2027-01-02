"""Independent replay of R9141 from layout seeds and fixed R9128/R9134 tables."""

import numpy as np


def _waves(table):
    """Audit all 256 transcripts and build a lookup indexed only by past replies."""
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
    np.testing.assert_array_equal(table["bits"], bits)
    ranks = table["ranks"]
    if (
        ranks.shape != (256, 8)
        or ranks.dtype.kind not in "iu"
        or np.any((ranks < 0) | (ranks >= 32))
        or np.any(np.diff(np.sort(ranks, axis=1), axis=1) == 0)
    ):
        raise ValueError("Expected eight distinct inspected ranks per transcript")

    # The first 32 hypotheses start at zero, the next 32 at one.
    axis = np.arange(32)
    switches = axis[None, :] > axis[:, None]
    hypotheses = np.vstack([switches, ~switches])
    waves = []
    for start, stop in ((0, 3), (3, 6), (6, 8)):
        width = stop - start
        stride = 1 << (8 - start)
        # Every completion of a given prefix must send the very same batch.
        batches = ranks[:, start:stop].reshape(1 << start, stride, width)
        if np.any(batches != batches[:, :1]):
            raise ValueError("Probe choice depends on an unavailable reply")
        for prefix, batch in enumerate(batches[:, 0]):
            if start == 0:
                np.testing.assert_array_equal(batch, [0, 11, 22])
                continue
            row = prefix * stride
            seen = ranks[row, :start]
            loss = np.count_nonzero(hypotheses[:, seen] != bits[row, :start], axis=1)
            best = np.flatnonzero(loss == loss.min())
            cuts = best[best // 32 == best[0] // 32] % 32 + 1
            # Derive equal-part boundaries directly, with larger parts first.
            size, extra = divmod(cuts[-1] - cuts[0] + 1, width + 1)
            proposed = [
                cuts[0] - 1 + j * size + min(j, extra) for j in range(1, width + 1)
            ]
            pool = dict.fromkeys([*proposed, *axis])
            expected = [i for i in pool if i < 32 and i not in seen][:width]
            np.testing.assert_array_equal(batch, expected)
        waves.append((batches[:, 0], 1 << np.arange(width - 1, -1, -1)))
    return waves


def _worlds(start, size):
    """Regenerate the historical cuts and current truths in physical site order."""
    history = np.empty((size, 31, 32), bool)
    maps = np.empty((size, 4, 64, 32), np.uint8)
    axis = np.arange(32)
    for i in range(size):
        seed = 9141000 + start + i
        rng = np.random.default_rng(seed)
        rank = rng.permutation(32)
        cuts = rng.permutation(np.arange(1, 32))
        reverse = rng.integers(2, size=(31, 1))
        history[i] = (rank >= cuts[:, None]) != reverse
        one = rng.integers(32, size=32)
        moved = rng.permutation(32)
        line = rank > axis[:, None]
        maps[i, 0, :32] = line
        maps[i, 1, :32] = line ^ (axis == one[:, None])
        maps[i, 2, :32] = moved > axis[:, None]
        maps[i, 3, :32] = line
        noise = np.random.default_rng([seed, 2])
        for cut in axis:
            pair = noise.choice(32, size=2, replace=False)
            maps[i, 3, cut, pair] ^= 1
        maps[i, :, 32:] = 1 - maps[i, :, :32]

    # Two distance sweeps suffice. The first starts at physical site zero.
    far = np.count_nonzero(history != history[:, :, :1], axis=1).argmax(axis=1)
    anchor = history[np.arange(size), :, far]
    distances = np.count_nonzero(history != anchor[:, :, None], axis=1)
    order = distances.argsort(axis=1)
    np.testing.assert_array_equal(
        np.take_along_axis(distances, order, axis=1), np.tile(axis, (size, 1))
    )
    return order, maps


def verify_trace(table, plan, raw):
    """Reproduce all responses and five error counts in bounded layout batches."""
    for key, shape, dtype in (
        ("order", (4096, 32), None),
        ("changes", (4096, 4, 64, 4), np.uint8),
        ("code", (4096, 4, 64), np.uint8),
        ("extra", (4096, 4, 64, 4), np.int8),
        ("errors", (4096, 4, 64, 5), None),
        ("by_site", (4096, 4, 5, 32), np.uint8),
    ):
        x = raw[key]
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (dtype is not None and x.dtype != dtype)
        ):
            raise ValueError(f"Unexpected {key} shape or dtype")
    waves = _waves(table)
    choices = plan["choice"]
    if (
        choices.shape != (256, 4)
        or choices.dtype.kind not in "iu"
        or np.any((choices < -1) | (choices >= 32))
        or np.any(choices[:, :3] < 0)
        or np.any(choices[:, :, None] == table["ranks"][:, None, :])
    ):
        raise ValueError("Expected an unobserved ninth rank or a selective stop")
    prior = np.round(table["posterior"], 12) > 0.5
    updated = np.round(plan["after"], 12) > 0.5
    eq = np.testing.assert_array_equal
    for start in range(0, 4096, 64):
        sl = slice(start, start + 64)
        order, maps = _worlds(start, 64)
        eq(raw["order"][sl], order)
        eq(np.unpackbits(raw["changes"][sl], axis=-1, bitorder="big"), maps)
        truth = np.take_along_axis(maps, order[:, None, None, :], axis=-1)
        code = np.zeros(truth.shape[:-1], int)
        for lookup, places in waves:
            reply = np.take_along_axis(truth, lookup[code], axis=-1)
            code = (code << len(places)) + reply @ places
        eq(raw["code"][sl], code)
        initial = prior[code]
        inverse = order.argsort(axis=1)[:, None, :]
        for arm in range(5):
            answer = initial
            if arm:
                rank = choices[code, arm - 1]
                skip = rank < 0
                safe = np.maximum(rank, 0)
                bit = np.take_along_axis(truth, safe[..., None], axis=-1)[..., 0]
                eq(raw["extra"][sl, ..., arm - 1], np.where(skip, -1, bit.astype(int)))
                answer = updated[code, safe, bit]
                answer[skip] = initial[skip]
            missed = truth != answer
            eq(raw["errors"][sl, ..., arm], missed.sum(axis=-1))
            # Map the totals across all 64 maps back from rank to physical site.
            physical = np.take_along_axis(missed.sum(axis=2), inverse, axis=-1)
            eq(raw["by_site"][sl, :, arm], physical)
