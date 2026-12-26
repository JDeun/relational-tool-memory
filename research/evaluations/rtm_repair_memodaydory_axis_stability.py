"""Trace confidence changes across perturbations of a paired decision rule."""

from collections.abc import Mapping

import numpy as np


def _inputs(z, o, p):
    if (
        type(z) is not np.ndarray
        or z.ndim != 2
        or not z.size
        or type(o) is not np.ndarray
        or o.shape != (*z.shape, 2)
        or type(p) is not np.ndarray
        or p.shape != z.shape
        or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (z, o, p))
    ):
        raise ValueError("Expected finite FP64 variant panels with paired orientations")


def routes(z, o, p):
    """Return per-variant sources and bits, and four original-support exit masks."""
    _inputs(z, o, p)
    own = np.abs(o) >= 0.25
    confident = np.abs(z) >= 0.25
    opposed = z > 0
    peer = ~own & own[..., ::-1] & confident[..., None]
    additional = ~own.any(axis=2) & confident & (np.abs(p) >= 0.25)
    source = np.zeros(o.shape, dtype=np.int8)
    source[own] = 1
    source[peer] = 2
    source[additional] = 3

    early = own & (o > 0)
    early[peer] = ((o[..., ::-1] > 0) ^ opposed[..., None])[peer]
    first = p[additional] > 0
    early[additional] = np.stack((first, first ^ opposed[additional]), axis=1)

    # An abstention has no bit. Its False sentinel cannot contradict a Yes.
    decided = source != 0
    conflict = (decided & (early != early[0])).any(axis=(0, 2))
    always = decided.all(axis=(0, 2))
    common = own[0] | peer[0]
    safe = additional[0] & ~conflict
    choices = np.stack(
        (
            common,
            decided[0],
            common | safe[:, None],
            common | (safe & always)[:, None],
        )
    )
    return {"source": source, "early": early, "choices": choices}


def verify(z, o, p, raw):
    """Rebuild every scalar decision and check both sides of every exit mask."""
    _inputs(z, o, p)
    if not isinstance(raw, Mapping) or not {"source", "early", "choices"} <= raw.keys():
        raise ValueError("Missing route traces")
    sources, early, choices = raw["source"], raw["early"], raw["choices"]
    variants, pairs = z.shape
    for key, value, dtype, shape in (
        ("source", sources, np.int8, (variants, pairs, 2)),
        ("early", early, np.bool_, (variants, pairs, 2)),
        ("choices", choices, np.bool_, (4, pairs, 2)),
    ):
        if (
            type(value) is not np.ndarray
            or value.dtype != dtype
            or value.shape != shape
        ):
            raise ValueError(f"Invalid {key} trace")

    for i in range(pairs):
        original = []
        no_flip = True
        unanimous = True
        for v in range(variants):
            relation = float(z[v, i])
            head = float(p[v, i])
            for side in (0, 1):
                x = float(o[v, i, side])
                other = float(o[v, i, 1 - side])
                if abs(x) >= 0.25:
                    source, bit = 1, x > 0
                elif abs(relation) < 0.25:
                    source, bit = 0, False
                elif abs(other) >= 0.25:
                    source, bit = 2, (other > 0) != (relation > 0)
                elif abs(head) >= 0.25:
                    source = 3
                    bit = (head > 0) != (side == 1 and relation > 0)
                else:
                    source, bit = 0, False
                if sources[v, i, side] != source or early[v, i, side] != bit:
                    raise ValueError(
                        f"Incorrect route at variant {v}, pair {i}, side {side}"
                    )
                if v == 0:
                    original.append((source, bit))
                if source == 0:
                    unanimous = False
                elif bit != original[side][1]:
                    no_flip = False
        for side, (source, _) in enumerate(original):
            common = source in (1, 2)
            expected = (
                common,
                source != 0,
                common or (source == 3 and no_flip),
                common or (source == 3 and no_flip and unanimous),
            )
            if tuple(choices[:, i, side]) != expected:
                raise ValueError(f"Incorrect exit mask at pair {i}, side {side}")
    return True
