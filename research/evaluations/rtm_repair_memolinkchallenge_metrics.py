"""R8156. Compare historical priors under paired intervention schedules."""

import numpy as np
from rtm_repair_memolinkexpand_metrics import _targets

_N = 8192
_ARMS = 21


def _validate(state, code, next_state, flipped, h):
    for name, x, shape, low, high in (
        ("state", state, (_N,), 0, 3),
        ("code", code, (_N,), 0, 7),
        ("next_state", next_state, (_N,), 1, 3),
        ("flipped", flipped, (_N,), 0, 1),
        ("current", h["current"], (_N, _ARMS), 0, 3),
        ("future", h["future"], (_N, _ARMS, 3), 0, 3),
        ("probe", h["probe"], (_N, _ARMS, 3), 0, 4),
        ("answer", h["answer"], (_N, _ARMS, 3), 0, 1),
    ):
        kinds = "biu" if name == "flipped" else "iu"
        if (
            x.shape != shape
            or x.dtype.kind not in kinds
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    if h["novel"].shape != (_N, _ARMS) or h["novel"].dtype.kind != "b":
        raise ValueError("novel")
    if (np.diff(np.sort(h["probe"], axis=-1), axis=-1) == 0).any():
        raise ValueError("Expected distinct probes")


def _conditional(hits, masks):
    n = masks.sum(axis=1, dtype=np.int64)
    counts = np.stack([hits[group].sum(axis=0, dtype=np.int64) for group in masks])
    # Preserve counts so a missing stratum can be identified by n=0.
    rate = np.divide(
        counts.sum(axis=-1),
        2 * n[:, None],
        out=np.zeros(counts.shape[:2], np.float64),
        where=n[:, None] > 0,
    )
    return n, counts, rate


def _differences(total):
    primary = total[..., :1] - total[..., [1, 2, 10]]
    # Changing which probes come first also changes the evidence available
    # for a reset. This comparison does not isolate reset behavior.
    schedule = total[..., 5:6] - total[..., 10:11]
    return np.concatenate((primary, schedule), axis=-1) / (2 * _N)


def metrics(state, code, next_state, flipped, h):
    """Compare all policies on two targets, weighting the targets equally."""
    _validate(state, code, next_state, flipped, h)
    code = code.astype(np.int64)
    actual = _targets(state, code)
    following = _targets(next_state, code)
    predicted = h["future"][np.arange(_N), :, next_state - 1]
    hits = np.stack(
        (h["current"] == actual[:, None], predicted == following[:, None]), axis=-1
    )
    counts = hits.sum(axis=0, dtype=np.int64)
    by_pair = hits.reshape(32, 256, _ARMS, 2).sum(axis=(1, 3), dtype=np.int64)
    total = counts.sum(axis=1)
    delta = _differences(total)
    rng = np.random.default_rng(815504)
    draw = rng.integers(32, size=(4096, 32))
    sampled = _differences(by_pair[draw].sum(axis=1))
    interval = np.quantile(sampled, (0.025, 0.975), axis=0).T
    improved = (delta[:3] >= (0.002, 0.002, 0.02)).all() & (interval[:3, 0] > 0).all()

    detected = h["novel"]
    unknown = ~np.isin(code, (0, 3, 5))[:, None]
    confusion = np.stack(
        (detected & unknown, detected & ~unknown, ~detected & unknown), axis=-1
    )
    flip_n, flip_hits, flip_rate = _conditional(
        hits, np.stack((flipped == 0, flipped == 1))
    )
    # Apply both schedules to the same subset for each discovery condition.
    masks = np.stack(
        (detected[:, 5], detected[:, 10], detected[:, 5] | detected[:, 10])
    )
    detect_n, detect_hits, detect_rate = _conditional(hits[:, [5, 10]], masks)
    return {
        "counts": counts,
        "byPair": by_pair,
        "rate": total / (2 * _N),
        "novelCounts": confusion.sum(axis=0, dtype=np.int64),
        "usage": (h["probe"][..., None] == np.arange(5)).sum(axis=0, dtype=np.int64),
        "delta": delta[:3],
        "interval": interval[:3],
        "improved": np.asarray(improved),
        "flipN": flip_n,
        "flipHits": flip_hits,
        "flipRate": flip_rate,
        "detectN": detect_n,
        "detectHits": detect_hits,
        "detectRate": detect_rate,
        "scheduleDelta": np.asarray(delta[3]),
        "scheduleInterval": interval[3],
    }
