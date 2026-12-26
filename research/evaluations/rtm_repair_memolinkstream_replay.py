"""R8163. Replay causal risk updates and decisions from the recorded probes."""

import numpy as np
from rtm_repair_memolinkchallenge_replay import _NEW, _condition
from rtm_repair_memolinkexpand_replay import (
    _ANSWER,
    _ORIGINAL,
    _PROJECT,
    _S,
    _best,
    _next,
)

_N = 8192
_TOL = 1e-12
_RATES = np.array([0.25, 0.50, 0.75])


def _validate(prob, count, h):
    for name, x, shape in (
        ("prob", prob, (_N, 4)),
        ("prior", h["prior"], (_N, 5, 8)),
        ("posterior", h["posterior"], (_N, 5, 8)),
        ("risk", h["risk"], (_N, 5)),
        ("loss", h["loss"], (_N, 5)),
    ):
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError(name)
        if name not in ("risk", "loss") and (abs(x.sum(-1) - 1) > _TOL).any():
            raise ValueError(name)
    for name, x, shape, limit in (
        ("count", count, (_N,), 8),
        ("probe", h["probe"], (_N, 5, 3), 4),
        ("answer", h["answer"], (_N, 5, 3), 1),
        ("current", h["current"], (_N, 5), 3),
        ("future", h["future"], (_N, 5, 3), 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x > limit).any()
        ):
            raise ValueError(name)
    if h["novel"].shape != (_N, 5) or h["novel"].dtype != np.bool_:
        raise ValueError("novel")


def _sequence(count, solo):
    # The posterior high-to-low odds for the historical contradiction
    # frequency are 7**(2*k-8). No current response enters these odds.
    k = count.astype(np.int64).reshape(32, 256)
    persistent = (1 + 6 / (1 + 7.0 ** (8 - 2 * k))) / 8
    code = (2 * solo[:, 0] + solo[:, 1]).reshape(32, 256)
    # Marginalize the unobserved simultaneous intervention bit.
    old = _ORIGINAL.reshape(4, 2).sum(1)[code]
    new = _NEW.reshape(4, 2).sum(1)[code]
    rates = np.empty((32, 256, 5))
    rates[:, :, 2:] = _RATES
    transition = (63 * np.eye(3) + np.full((3, 3), 1 / 3)) / 64
    weights = np.full((32, 2, 3), 1 / 3)
    for t in range(256):
        # Read the state before this case. Only the first two independently
        # specified interventions update the filter for later cases.
        rates[:, t, :2] = weights @ _RATES
        p = persistent[:, t, None]
        novelty = (1 - _RATES) * p + _RATES * (1 - p)
        likelihood = old[:, t, None] * (1 - novelty) + new[:, t, None] * novelty
        weights *= likelihood[:, None, :]
        weights /= weights.sum(-1, keepdims=True)
        weights[:, 0] = weights[:, 0] @ transition
    novelty = persistent[..., None] * (1 - rates) + (1 - persistent[..., None]) * rates
    prior = (1 - novelty[..., None]) * _ORIGINAL + novelty[..., None] * _NEW
    observed = (1 - novelty) * old[..., None] + novelty * new[..., None]
    return (
        rates.reshape(_N, 5),
        -np.log(observed).reshape(_N, 5),
        prior.reshape(_N, 5, 8),
    )


def _verify(saved, expected, name):
    np.testing.assert_allclose(saved, expected, rtol=0, atol=_TOL, err_msg=name)


def replay(prob, count, h):
    """Verify the pre-case estimates, optimal final checks, and posterior choices."""
    _validate(prob, count, h)
    np.testing.assert_array_equal(h["probe"][..., 0], 2, err_msg="probe 0")
    np.testing.assert_array_equal(h["probe"][..., 1], 3, err_msg="probe 1")
    solo = h["answer"][:, 0, :2]
    if not (h["answer"][:, :, :2] == solo[:, None]).all():
        raise ValueError("Inconsistent solo answers")
    risk, loss, prior = _sequence(count, solo)
    for key, expected in (("risk", risk), ("loss", loss), ("prior", prior)):
        _verify(h[key], expected, key)
    source = prob[:, _S]
    used = np.zeros((_N, 5), bool)
    used[:, 2:4] = True
    first = (_ANSWER[2] == solo[:, :1]) & (_ANSWER[3] == solo[:, 1:])
    compatible = first.copy()
    modes = np.empty((_N, 5, 4), np.int64)
    novel = np.empty((_N, 5), bool)
    for method in range(5):
        mass, _ = _condition(source, prior[:, method], first)
        third = _next(mass, used, False)
        np.testing.assert_array_equal(
            h["probe"][:, method, 2], third, err_msg=f"probe {method}"
        )
        matches = first & (_ANSWER[third] == h["answer"][:, method, 2, None])
        compatible &= matches
        if not compatible.any(axis=1).all():
            raise ValueError("Inconsistent final answers across methods")
        mass, novel[:, method] = _condition(source, prior[:, method], matches)
        _verify(h["posterior"][:, method], mass.reshape(_N, 4, 8).sum(1), "posterior")
        modes[:, method] = _best((mass @ _PROJECT).reshape(_N, 4, 4))
    current, future = modes[..., 0], modes[..., 1:]
    for key, expected in (("current", current), ("future", future), ("novel", novel)):
        np.testing.assert_array_equal(h[key], expected, err_msg=key)
    return current, future, novel
