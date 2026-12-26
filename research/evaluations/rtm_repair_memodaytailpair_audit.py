"""Check the common final reader without calling the production policy or fit."""

import numpy as np
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_certificate import _check
from rtm_repair_memodaytwinnative_audit import eq

FIELDS = (("x", "avgX"), ("z", "avgZ"), ("h", "tail"))


def _endpoints(raw, width):
    for key, _ in FIELDS:
        a = raw[key]
        if (
            a.shape != (2, 64, 4, width)
            or a.dtype != np.float32
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"Invalid endpoint states for {key}")


def certify(train, index, head, width):
    """Check all six ridge objectives from report bits and the primal equations."""
    _endpoints(train, width)
    facts = 2.0 * _labels(index, 926701) - 1.0
    ticks = np.arange(9, dtype=float)
    weights = np.column_stack((ticks, 8 - ticks)) / 8
    errors = np.empty((3, 2))
    for lang in (0, 1):
        target = (weights @ facts[lang::2].reshape(128, 2).T).ravel()
        for j, (key, name) in enumerate(FIELDS):
            ends = train[key][:, lang::2].astype(float).reshape(2, -1)
            states = (weights @ ends).reshape(9, 128, width)
            errors[j, lang] = _check(head, name, lang, states, target)
    return errors


def project(states, head, name):
    """Use raw-unit slopes on centered states for every leading axis."""
    result = np.empty(states.shape[:-1])
    for lang in (0, 1):
        mu, sd, w, b = [head[f"{name}_{k}"][lang] for k in ("loc", "sd", "w", "bias")]
        result[..., lang::2, :] = (states[..., lang::2, :, :] - mu) @ (w / sd) + b
    return result.reshape(*states.shape[:-3], 16, 16)


def projections(raw, head, score):
    """Project each endpoint once, then blend scores via linearity."""
    eq(score.shape, (10, 9, 16, 16))
    x, z, h = [project(raw[key], head, name) for key, name in FIELDS]
    inside, post = project(raw["shifted"], head, "tail")
    p = np.arange(9)[:, None, None] / 8

    def mix(pair):
        a, b = pair
        return b + p * (a - b)

    off = h.mean(0)
    hard = np.where(p > 0.5, h[0], np.where(p < 0.5, h[1], off))
    expected = np.stack(
        [
            inside,
            post,
            np.broadcast_to(off, inside.shape),
            mix(h),
            2 * mix(1 / (1 + np.exp(-h))) - 1,
            hard,
            mix(x),
            mix(z),
            inside[::-1],
            inside,
        ]
    )
    np.testing.assert_allclose(score, expected, rtol=0, atol=1e-9, equal_nan=False)
    eq(score > 0, expected > 0)
    return np.max(np.abs(score - expected))


def capture(raw, width):
    """Distinguish a reproducible failure of a hook from malformed evidence."""
    _endpoints(raw, width)
    eq(raw["shifted"].shape, (2, 9, 64, 4, width))
    eq(raw["shifted"].dtype, np.float32)
    eq(raw["errors"].shape, (16, 8, 2))
    eq(raw["lengths"].shape, (16, 2))
    eq(raw["ns"].shape, (16, 9, 3, 3))
    eq(raw["unbound"].shape, (24, 3))
    rng = np.random.default_rng(948701)
    eq(raw["order"], np.stack([rng.permutation(27) for _ in range(16)]))
    if (
        not all(np.isfinite(a).all() for a in raw.values())
        or raw["ns"].min() <= 0
        or raw["lengths"].min() <= 0
        or (raw["lengths"][:, 0] > raw["lengths"][:, 1]).any()
        or min(raw["errors"].min(), raw["unchanged"], raw["neutral"]) < 0
    ):
        raise ValueError("Invalid capture diagnostics")
    general = raw["unbound"]
    return bool(
        raw["errors"].max() <= 0.001
        and raw["unchanged"] == 0
        and raw["neutral"] == 0
        and (raw["shifted"][:, 4] == raw["h"].mean(0)).all()
        and (general[:, 0] == 0).all()
        and np.array_equal(general[:, 1], general[:, 2])
    )
