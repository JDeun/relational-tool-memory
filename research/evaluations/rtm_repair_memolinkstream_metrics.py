"""R8162. Score frozen forecasts over switching and stationary streams."""

import numpy as np
from rtm_repair_memolinkexpand_metrics import _targets

_GRID = (2, 8192)
_ARMS = (*_GRID, 5)
_PHASES = (2, 32, 4, 64, 5)


def _validate(state, code, nxt, h):
    for name, x, shape, lo, hi in (
        ("state", state, _GRID, 0, 3),
        ("code", code, _GRID, 0, 7),
        ("nxt", nxt, _GRID, 1, 3),
        ("current", h["current"], _ARMS, 0, 3),
        ("future", h["future"], (*_ARMS, 3), 0, 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < lo).any()
            or (x > hi).any()
        ):
            raise ValueError(name)
    for name in ("risk", "loss"):
        x = h[name]
        if (
            x.shape != _ARMS
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (name == "risk" and (x > 1).any())
        ):
            raise ValueError(name)


def _gains(scores):
    # The last axis is ordered online, cumulative, then the three fixed risks.
    # Loss enters negated so that each metric selects its own highest score.
    return np.stack(
        (
            scores[..., 0] - scores[..., 1],
            scores[..., 0] - scores[..., 2:].max(axis=-1),
        ),
        axis=-1,
    )


def metrics(state, code, nxt, h):
    """Phases are assigned here, after all predictions and risks are frozen."""
    _validate(state, code, nxt, h)
    code = code.astype(np.int64)
    observed = h["current"] == _targets(state, code)[..., None]
    selected = np.take_along_axis(h["future"], nxt[..., None, None] - 1, axis=-1)[
        ..., 0
    ]
    following = selected == _targets(nxt, code)[..., None]
    hits = np.stack((observed, following), axis=-1)
    counts = hits.sum(axis=1, dtype=np.int64)
    accuracy = hits.mean(axis=-1)
    rate = accuracy.mean(axis=1)
    risk = h["risk"].astype(np.float64, copy=False).reshape(_PHASES)
    loss = h["loss"].astype(np.float64, copy=False)
    mean_loss = loss.mean(axis=1)

    delta = _gains(np.stack((rate[0], -mean_loss[0])))
    # A paired draw keeps all 256 consecutive cases, including both outcomes,
    # for every method in each sampled stream.
    stream = (
        np.stack((accuracy[0], -loss[0]), axis=1).reshape(32, 256, 2, 5).mean(axis=1)
    )
    draws = np.random.default_rng(816104).integers(32, size=(4096, 32))
    sampled = _gains(stream[draws].mean(axis=1))
    interval = np.quantile(sampled, (0.025, 0.975), axis=0).transpose(1, 2, 0)
    stable = rate[1, 0] - rate[1, 2]
    improved = (
        (delta[0] >= 0.002).all()
        and (delta[1] >= 0.001).all()
        and (interval[..., 0] > 0).all()
        and stable >= -0.002
    )
    return {
        "counts": counts,
        "rate": rate,
        "meanLoss": mean_loss,
        "phaseRate": accuracy.reshape(_PHASES).mean(axis=(1, 3)),
        "phaseRisk": risk.mean(axis=(1, 3)),
        "phaseLoss": loss.reshape(_PHASES).mean(axis=(1, 3)),
        "lateRisk": risk[:, :, :, 32:].mean(axis=(1, 3)),
        "delta": delta,
        "interval": interval,
        "stableDelta": np.asarray(stable),
        "improved": np.asarray(improved),
    }
