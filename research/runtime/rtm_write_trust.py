"""R5588. Freeze a trust rate at each observed write; replay it until the next write."""

import numpy as np

VIEWS = ("hidden", "preMLP", "coefficients", "write", "raw", "rawOuter", "common")
WIDTH = 55


def event_rows(h, b, k, due, later):
    if (
        not (h.shape == b.shape == k.shape == due.shape == later.shape)
        or (k < due).any()
        or (b < 0).any()
        or (b >= 9).any()
    ):
        raise ValueError("Need path-relative times")
    refresh = (later > due) & (k >= later)
    event = k == np.where(refresh, later, due)
    rows = np.flatnonzero(event)
    route = 9 * h + b
    labels = 2 * route + refresh
    if len(np.unique(labels[event])) != len(rows):
        raise ValueError("Ambiguous write")
    slots = np.full(labels.max() + 1, -1, dtype=int)
    slots[labels[event]] = np.arange(len(rows))
    current = slots[labels]
    first = slots[2 * route]
    if (current < 0).any() or (first < 0).any():
        raise ValueError("Missing write")
    np.testing.assert_array_equal(k[rows[current]], np.where(refresh, later, due))
    return rows, current, first, refresh


def features(p, a, lag, signals, raw):
    if (
        len(signals) != 4
        or raw.shape != (*a.shape, 16)
        or any(z.shape != raw.shape for z in signals)
    ):
        raise ValueError("Need four paired signals plus raw memory")
    pp, age = np.broadcast_arrays(p, lag, a)[0:2]
    if (age < 0).any():
        raise ValueError("Observation not available")
    common = np.stack(
        (np.ones_like(a), pp, a, pp - a, abs(pp - a), age > 0, np.tanh(age / 8)), -1
    )
    product = (raw[..., 4:7, None] * raw[..., None, 8:]).reshape(*a.shape, 24)
    arms = [
        *map(np.tanh, signals),
        raw,
        np.concatenate((raw, product), axis=-1),
        raw[..., :0],
    ]
    for arm in arms:
        x = np.zeros((*a.shape, WIDTH))
        x[..., :7] = common
        x[..., 7 : 7 + arm.shape[-1]] = arm
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite input")
        yield x


def rates(features, beta):
    if beta.shape != (2, len(VIEWS), WIDTH):
        raise ValueError("Wrong head")
    values = []
    for j, x in enumerate(features):
        values.append(np.einsum("rnf,qf->qrn", x, beta[:, j]))
    if len(values) != len(VIEWS) or x[..., 7:].any():
        raise ValueError("Missing common-only input")
    off = np.einsum("rnf,qf->qrn", x, beta[:, 0])
    z = np.stack([*values, off], axis=1)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite decision")
    return z.clip(0, 1)
