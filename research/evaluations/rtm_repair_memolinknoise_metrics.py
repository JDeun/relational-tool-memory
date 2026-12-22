"""R8174. Paired effects of rechecks, error dependence and historical evidence."""

import numpy as np
from rtm_repair_memolinkexpand_metrics import _targets

_N = 8192
_ARMS = 6


def _validate(state, code, nxt, common, h):
    for name, x, shape, low, high in (
        ("state", state, (_N,), 0, 3),
        ("code", code, (_N,), 0, 7),
        ("nxt", nxt, (_N,), 1, 3),
        ("common", common, (_N,), 0, 1),
        ("current", h["current"], (_N, _ARMS), 0, 3),
        ("future", h["future"], (_N, _ARMS, 3), 0, 3),
        ("probe", h["probe"], (_N, _ARMS, 3), 0, 6),
    ):
        kinds = "biu" if name == "common" else "iu"
        if (
            x.shape != shape
            or x.dtype.kind not in kinds
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    probe = h["probe"]
    if (
        not (probe[..., :2] == (2, 3)).all()
        or not np.isin(probe[..., 2], (0, 1, 4, 5, 6)).all()
    ):
        raise ValueError("Expected two noisy reports followed by an exact check")
    if (probe[:, 1, 2] >= 5).any():
        raise ValueError("The no-recheck policy cannot inspect an original report")


def _comparisons(hits):
    # Pair by stream to keep the entire online trajectory and both outcomes.
    sums = hits.reshape(32, 256, _ARMS, 2).sum(axis=(1, 3), dtype=np.int64)
    leads = sums[:, :1] - sums[:, 1:]
    delta = leads.sum(axis=0) / (2 * _N)
    rows = np.random.default_rng(817304).integers(32, size=(4096, 32))
    interval = np.quantile(leads[rows].sum(axis=1) / (2 * _N), (0.025, 0.975), axis=0).T
    # The naive fifth control is descriptive only.
    enough = (delta[:4] >= (0.01, 0.002, 0.002, 0.002)) & (interval[:4, 0] > 0)
    passed = np.array((enough[0], enough[1] and enough[2], enough[3]))
    return delta, interval, passed


def metrics(state, code, nxt, common, h):
    """Compare the six fixed traces, weighting current and next cases equally."""
    _validate(state, code, nxt, common, h)
    code = code.astype(np.int64)
    now = h["current"] == _targets(state, code)[:, None]
    future = h["future"][np.arange(_N), :, nxt - 1]
    later = future == _targets(nxt, code)[:, None]
    hits = np.stack((now, later), axis=-1)
    counts = hits.sum(axis=0, dtype=np.int64)
    delta, interval, passed = _comparisons(hits)
    groups = np.stack((common == 0, common == 1))
    n = groups.sum(axis=1, dtype=np.int64)
    group_hits = np.stack([hits[g].sum(axis=0, dtype=np.int64) for g in groups])
    group_rate = np.divide(
        group_hits.sum(axis=-1),
        2 * n[:, None],
        out=np.zeros((2, _ARMS)),
        where=n[:, None] > 0,
    )
    primary, control = hits[:, 0], hits[:, 1]
    return {
        "counts": counts,
        "rate": counts.sum(axis=1) / (2 * _N),
        "delta": delta,
        "interval": interval,
        "passed": passed,
        "improved": np.asarray(passed.all()),
        "usage": (h["probe"][..., 2, None] == np.arange(7)).sum(axis=0, dtype=np.int64),
        "groupN": n,
        "groupHits": group_hits,
        "groupRate": group_rate,
        "saved": (primary & ~control).sum(axis=0, dtype=np.int64),
        "lost": (~primary & control).sum(axis=0, dtype=np.int64),
    }
