"""Acquire single-setting receipts from live, in-memory library calls."""

from itertools import product

import numpy as np
import rtm_repair_switchboard_tools as tools
import rtm_repair_switchboard_world as world

STAGES = ("past0", "past1", "probe0", "probe1")
F = len(tools.FAMILIES)


def vocabulary():
    """Check that each request isolates one flag, for every input variant."""
    rows = []
    for family, variant, stage in product(range(F), range(4), STAGES):
        flag = int(stage[-1])
        pair = []
        inputs = set()
        for bit in (0, 1):
            results = []
            for other in (0, 1):
                flags = (bit, other) if flag == 0 else (other, bit)
                request, result = tools.call(family, flags, stage, variant)
                inputs.add(request)
                results.append(result)
            if results[0] != results[1]:
                raise ValueError("Unrelated flag affected the response")
            pair.append(results[0])
        if len(inputs) != 1 or pair[0] == pair[1]:
            raise ValueError("Ambiguous receipt or request depends on flags")
        rows.append(pair)
    return np.asarray(rows, dtype=np.str_).reshape(F, 4, 4, 2)


def _array(array, shape, upper):
    x = np.asarray(array)
    if (
        x.shape != shape
        or x.dtype.kind not in "iu"
        or (x < 0).any()
        or (x > upper).any()
    ):
        raise ValueError("Invalid switchboard array")
    return x.astype(np.int8, copy=True)


def _inputs(w, book):
    shape = np.shape(w["variant"])
    if len(shape) != 3 or shape[0] != F or min(shape) < 1:
        raise ValueError("Expected family, path and time axes")
    table = np.asarray(book)
    if (
        table.shape != (F, 4, 4, 2)
        or table.dtype.kind != "U"
        or (table[..., 0] == table[..., 1]).any()
    ):
        raise ValueError("Invalid response vocabulary")
    return (
        _array(w["source"], (*shape, 4), 1),
        _array(w["variant"], shape, 3),
        table.copy(),
    )


def _decode(raw, pair):
    # Only the observed string and the public response pair determine the bit.
    match = raw[..., None] == pair
    if not (match.sum(-1) == 1).all():
        raise ValueError("Unknown or ambiguous library response")
    return match[..., 1].astype(np.int8), raw


def previous(w, book):
    """Read both flags of both original services through four separate calls."""
    source, variant, table = _inputs(w, book)
    responses = []
    for f, p, t in np.ndindex(variant.shape):
        v = int(variant[f, p, t])
        row = source[f, p, t]
        for j in range(4):
            offset = 2 * (j // 2)
            flags = (int(row[offset]), int(row[offset + 1]))
            responses.append(tools.call(f, flags, STAGES[j % 2], v)[1])
    raw = np.asarray(responses, dtype=np.str_).reshape(source.shape)
    family = np.arange(F)[:, None, None, None]
    pair = table[family, variant[..., None], np.arange(4) % 2]
    return _decode(raw, pair)


def observer(w, book):
    """Allow one synchronous probe per policy and world at each time step."""
    source, variant, table = _inputs(w, book)
    fresh = _array(w["fresh"], source.shape, 1)
    route = _array(w["route"], (5, *source.shape), 4)
    _, paths, length = variant.shape
    shape = (3, 5, F, paths)
    next_time = 0

    def purchase(t, flip):
        nonlocal next_time
        flip = np.asarray(flip)
        if (
            isinstance(t, bool)
            or not isinstance(t, (int, np.integer))
            or t != next_time
            or t >= length
            or flip.shape != shape
            or flip.dtype.kind not in "iu"
            or (flip < -1).any()
            or (flip > 3).any()
        ):
            raise ValueError("Invalid or repeated intervention")
        next_time += 1
        cell = int(t) % 4
        offset = 2 * (cell // 2)
        stage = 2 + cell % 2
        mask = flip[..., None] == np.arange(4)
        bits = world.apply(source[..., t, :] ^ mask, route[..., t, :], fresh[..., t, :])
        variants = variant[..., t]
        responses = []
        for method, env, f, p in np.ndindex(shape):
            row = bits[method, env, f, p]
            flags = (int(row[offset]), int(row[offset + 1]))
            v = int(variants[f, p])
            responses.append(tools.call(f, flags, STAGES[stage], v)[1])
        raw = np.asarray(responses, dtype=np.str_).reshape(shape)
        pair = table[np.arange(F)[:, None], variants, stage]
        return _decode(raw, pair)

    return purchase
