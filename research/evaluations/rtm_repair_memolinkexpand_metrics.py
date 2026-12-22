"""R8153. Score the observed and held-out state under the same relation."""

import numpy as np

_N = 8192
_ARMS = 14


def _validate(state, code, next_state, h):
    for name, value, shape, low, high in (
        ("state", state, (_N,), 0, 3),
        ("code", code, (_N,), 0, 7),
        ("next_state", next_state, (_N,), 1, 3),
        ("current", h["current"], (_N, _ARMS), 0, 3),
        ("future", h["future"], (_N, _ARMS, 3), 0, 3),
        ("probe", h["probe"], (_N, _ARMS, 3), 0, 4),
        ("answer", h["answer"], (_N, _ARMS, 3), 0, 1),
    ):
        if (
            value.shape != shape
            or value.dtype.kind not in "iu"
            or (value < low).any()
            or (value > high).any()
        ):
            raise ValueError(name)
    if h["novel"].shape != (_N, _ARMS) or h["novel"].dtype.kind != "b":
        raise ValueError("novel")
    if (np.diff(np.sort(h["probe"], axis=2), axis=2) == 0).any():
        raise ValueError("Expected three distinct probes")


def _targets(state, code):
    # The code bits are responses to 10, 01, 11, in descending order.
    # Evaluate the second service with the input bits exchanged.
    a = (code >> 2) & 1
    b = (code >> 1) & 1
    both = 3 * (code & 1)
    return np.choose(state.astype(np.int64), (0, 2 * b + a, 2 * a + b, both))


def _lead(total):
    rivals = np.stack((total[..., 1], total[..., 3], total[..., 4:].max(-1)), axis=-1)
    return (total[..., :1] - rivals) / (2 * _N)


def _fraction(num, denom):
    # Store finite zeros for empty denominators. The accompanying counts
    # distinguish an undefined fraction from an observed zero.
    return np.divide(num, denom, out=np.zeros(_ARMS, np.float64), where=denom > 0)


def metrics(state, code, next_state, h):
    """Score each frozen policy on the same two states and same service draws."""
    _validate(state, code, next_state, h)
    code = code.astype(np.int64)
    observed = h["current"] == _targets(state, code)[:, None]
    # Look up the revealed next state only after all three answers are fixed.
    future = h["future"][np.arange(_N), :, next_state - 1]
    following = future == _targets(next_state, code)[:, None]
    hits = np.stack((observed, following), axis=2)
    counts = hits.sum(axis=0, dtype=np.int64)
    by_pair = hits.reshape(32, 256, _ARMS, 2).sum(axis=(1, 3), dtype=np.int64)
    total = counts.sum(axis=1)
    delta = _lead(total)
    indices = np.random.default_rng(815204).integers(32, size=(4096, 32))
    interval = np.quantile(
        _lead(by_pair[indices].sum(axis=1)), (0.025, 0.975), axis=0
    ).T
    improved = (delta >= (0.01, 0.01, 0.005)).all() & (interval[:, 0] > 0).all()

    code_hits = np.zeros((8, _ARMS, 2), np.int64)
    np.add.at(code_hits, code, hits)
    novel = ~np.isin(code, (0, 3, 5))[:, None]
    detected = h["novel"]
    tp = (detected & novel).sum(axis=0, dtype=np.int64)
    fp = (detected & ~novel).sum(axis=0, dtype=np.int64)
    fn = (~detected & novel).sum(axis=0, dtype=np.int64)
    return {
        "counts": counts,
        "byPair": by_pair,
        "rate": total / (2 * _N),
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(improved),
        "codeN": np.bincount(code, minlength=8),
        "codeHits": code_hits,
        "novelCounts": np.stack((tp, fp, fn), axis=1),
        "precision": _fraction(tp, tp + fp),
        "recall": _fraction(tp, tp + fn),
        "usage": (h["probe"][..., None] == np.arange(5)).sum(axis=0, dtype=np.int64),
    }
