"""R8177. Score the effect of feeding the third response into later cases."""

import numpy as np
from rtm_repair_memolinkexpand_metrics import _targets


def _validate(state, code, nxt, direction, bounds, h):
    for name, x, shape, low, high in (
        ("state", state, (8192,), 0, 3),
        ("code", code, (8192,), 0, 7),
        ("nxt", nxt, (8192,), 1, 3),
        ("direction", direction, (32,), 0, 1),
        ("bounds", bounds, (32, 3), 1, 255),
        ("current", h["current"], (8192, 6), 0, 3),
        ("future", h["future"], (8192, 6, 3), 0, 3),
        ("probe", h["probe"], (8192, 6, 3), 0, 6),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    if (bounds[:, 1:] <= bounds[:, :-1]).any():
        raise ValueError("Expected ascending bounds")
    probe = h["probe"]
    if (
        not (probe[..., :2] == (2, 3)).all()
        or not np.isin(probe[..., 2], (0, 1, 4, 5, 6)).all()
    ):
        raise ValueError("Expected two noisy probes and one exact reply")
    for name, shape in (("risk", (8192, 6, 2)), ("loss", (8192, 6))):
        x = h[name]
        if (
            x.shape != shape
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (name == "risk" and (x > 1 + 1e-12).any())
        ):
            raise ValueError(name)


def _late(g, direction, bounds):
    # Assign real phase boundaries only after all forecasts have been made.
    edges = np.column_stack(
        (np.zeros(32, int), bounds.astype(np.int64), np.full(32, 256))
    )
    mid = (edges[:, 1:] + edges[:, :-1]) // 2
    t = np.arange(256)
    late = (t >= mid[..., None]) & (t < edges[:, 1:, None])
    mask = late[None, ...] & (
        direction[None, :, None, None] == np.arange(2)[:, None, None, None]
    )
    n = mask.sum(axis=(1, 3), dtype=np.int64)
    total = np.einsum("dspt,stm->dpm", mask, g.reshape(32, 256, 6), dtype=np.float64)
    mean = np.divide(
        total, n[..., None], out=np.zeros_like(total), where=n[..., None] > 0
    )
    return n, mean


def _gaps(scores):
    # Larger is better. Negating loss selects the lowest-loss fixed g.
    rivals = np.stack(
        (scores[..., 1], scores[..., 2:5].max(-1), scores[..., 5]), axis=-1
    )
    return scores[..., :1] - rivals


def metrics(state, code, nxt, direction, bounds, h):
    """Compare both outcomes and the pre-observation loss on paired streams."""
    _validate(state, code, nxt, direction, bounds, h)
    code = code.astype(np.int64)
    observed = h["current"] == _targets(state, code)[:, None]
    prediction = h["future"][np.arange(8192), :, nxt - 1]
    following = prediction == _targets(nxt, code)[:, None]
    hits = np.stack((observed, following), axis=2)
    counts = hits.sum(axis=0, dtype=np.int64)
    rate = counts.sum(axis=1) / (2 * len(state))
    loss = h["loss"].mean(axis=0, dtype=np.float64)
    delta = _gaps(rate)
    stream = hits.reshape(32, 256, 6, 2).mean(axis=(1, 3))
    draw = np.random.default_rng(817604).integers(32, size=(4096, 32))
    interval = np.quantile(_gaps(stream[draw].mean(axis=1)), (0.025, 0.975), axis=0).T
    improved = (delta[:2] >= 0.002).all() & (interval[:2, 0] > 0).all()
    n, mean = _late(h["risk"][:, :, 1], direction, bounds)
    return {
        "counts": counts,
        "rate": rate,
        "meanLoss": loss,
        "delta": delta,
        "lossDelta": _gaps(-loss),
        "interval": interval,
        "improved": np.asarray(improved),
        "lateN": n,
        "lateMean": mean,
        "usage": (h["probe"][..., 2, None] == np.arange(7)).sum(axis=0, dtype=np.int64),
    }
