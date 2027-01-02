"""R8150. Two-question effective-state accuracy and adaptive query diagnostics."""

import numpy as np
from rtm_repair_memodriftprobe_filter import _map
from rtm_repair_memolinkprobe_filter import _ANSWERS, _value

_N = 8192


def _validate(truth, state, cause, h):
    for name, x, shape, high in (
        ("truth", truth, (_N,), 3),
        ("state", state, (_N,), 3),
        ("cause", cause, (_N,), 2),
        ("probe", h["probe"], (_N, 8, 2), 3),
        ("answer", h["answer"], (_N, 8, 2), 1),
        ("paths", h["paths"], (_N, 8, 3), 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    if (h["probe"][:, :, 0] == h["probe"][:, :, 1]).any():
        raise ValueError("A policy repeated its first probe")
    for name, width in (("belief", 3), ("post", 4)):
        x = h[name]
        if (
            x.shape != (_N, 8, 3, width)
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or not np.allclose(x.sum(-1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError(name)


def _branches(h):
    # T's initial distribution is .5*S + .25*swap(S) + .25*point_mass(0).
    # Invert this public transform, without using the latent state or cause.
    t = h["post"][:, 0, 0]
    s = (8 * t - 4 * t[:, [0, 2, 1, 3]]) / 3
    s[:, 0] -= 1 / 3
    if (s < -1e-12).any():
        raise ValueError("Initial posterior is inconsistent with relation priors")
    mass = (s.clip(min=0)[..., None] * np.array([0.5, 0.25, 0.25])).reshape(_N, 12)
    first = h["probe"][:, :2, 0]
    decisions = []
    for bit in (0, 1):
        branch = mass[:, None, :] * (_ANSWERS[first] == bit)
        p = branch.sum(axis=2, keepdims=True)
        if (p <= 0).any():
            raise ValueError("Both replies must be possible for branch comparison")
        score = _value(branch / p)
        np.put_along_axis(score, first[..., None], -1.0, axis=2)
        decisions.append(_map(score))
    a, b = decisions
    actual = np.where(h["answer"][:, :2, 0] == 0, a, b)
    if not np.array_equal(actual, h["probe"][:, :2, 1]):
        raise ValueError("Second probe does not follow the recorded first answer")
    return np.stack(
        [np.bincount(col, minlength=16).reshape(4, 4) for col in (4 * a + b).T]
    )


def _lead(counts):
    rival = np.stack((counts[..., 2:8].max(-1), counts[..., 1]), axis=-1)
    return (counts[..., :1] - rival) / _N


def _comparison(hits):
    by_pair = hits.reshape(32, 256, 10).sum(axis=1, dtype=np.int64)
    counts = by_pair.sum(axis=0)
    rows = np.random.default_rng(814903).integers(32, size=(4096, 32))
    samples = by_pair[rows].sum(axis=1)
    interval = np.quantile(_lead(samples), (0.025, 0.975), axis=0).T
    delta = _lead(counts)
    improved = (delta >= (0.02, 0.005)).all() & (interval[:, 0] > 0).all()
    return {
        "byPair": by_pair,
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(improved),
    }


def metrics(truth, state, cause, h):
    """Methods eight and nine are the raw service state and no-check MAP."""
    _validate(truth, state, cause, h)
    trajectory = h["paths"] == truth[:, None, None]
    hits = np.column_stack((trajectory[:, :, 2], state == truth, trajectory[:, 0, 0]))
    groups = 4 * cause.astype(np.int64) + state.astype(np.int64)
    strata = np.zeros((12, 10), np.int64)
    np.add.at(strata, groups, hits)
    first = trajectory[:, 0, [0, 1, 0]]
    last = trajectory[:, 0, [1, 2, 2]]
    effects = np.stack((~first & last, first & ~last), axis=-1).sum(axis=0)
    branches = _branches(h)
    return {
        **_comparison(hits),
        "strataN": np.bincount(groups, minlength=12).reshape(3, 4),
        "strataHits": strata.reshape(3, 4, 10),
        "trajectory": trajectory.sum(axis=0, dtype=np.int64),
        "effects": effects,
        "usage": (h["probe"][..., None] == np.arange(4)).sum(axis=0, dtype=np.int64),
        "branches": branches,
        "adaptive": branches.sum(axis=(1, 2)) - branches.trace(axis1=1, axis2=2),
    }
