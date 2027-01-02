"""R8175. Replay noisy singleton reports and exact checks on 32 latent worlds."""

import numpy as np
from rtm_repair_memolinkchallenge_replay import _NEW
from rtm_repair_memolinkexpand_replay import (
    _ANSWER,
    _BRANCH,
    _ORIGINAL,
    _PROJECT,
    _RULE,
    _S,
    _best,
)

_N = 8192
_TOL = 1e-12
_H = np.array([0.25, 0.5, 0.75])
_SHARED = np.array([3, 0, 0, 1]) / 4
_INDEPENDENT = np.array([9, 3, 3, 1]) / 16
# Probe codes 5 and 6 read the original singleton bits, not another noisy copy.
_PROBES = np.array([0, 1, 4, 5, 6])
_ORIGINAL_BIT = np.array([0, 1, 4, 2, 3])


def _validate(prob, count, calibration, h):
    for name, x, shape, upper in (
        ("count", count, (_N,), 8),
        ("calibration", calibration, (_N, 4, 2), 1),
        ("probe", h["probe"], (_N, 6, 3), 6),
        ("answer", h["answer"], (_N, 6, 3), 1),
        ("current", h["current"], (_N, 6), 3),
        ("future", h["future"], (_N, 6, 3), 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x > upper).any()
        ):
            raise ValueError(name)
    for name, x, shape in (
        ("prob", prob, (_N, 4)),
        ("risk", h["risk"], (_N, 6)),
        ("shared", h["shared"], (_N,)),
        ("prior", h["prior"], (_N, 6, 8)),
        ("posterior", h["posterior"], (_N, 6, 8)),
    ):
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (x > 1 + _TOL).any()
            or (name not in ("risk", "shared") and (abs(x.sum(-1) - 1) > _TOL).any())
        ):
            raise ValueError(name)


def _likelihood(calibration, observed):
    history = calibration.astype(np.int64) @ np.array([2, 1])
    common = _SHARED[history].prod(axis=1)
    independent = _INDEPENDENT[history].prod(axis=1)
    shared = common / (common + independent)
    assumed = np.broadcast_to(shared[:, None], (_N, 6)).copy()
    assumed[:, 2] = 0
    assumed[:, 3] = 0.5
    # Each candidate rule determines exactly one pair of report errors.
    error = (observed.astype(np.int64) @ np.array([2, 1]))[:, None] ^ (
        np.arange(8) >> 1
    )
    weight = assumed[..., None]
    likelihood = (
        weight * _SHARED[error[:, None]] + (1 - weight) * _INDEPENDENT[error[:, None]]
    )
    likelihood[:, 5] = error == 0
    return shared, likelihood


def _sequence(count, likelihood):
    k = count.astype(np.int64)
    high, low = 7**k, 7 ** (8 - k)
    stable = (7 * high + low) / (8 * (high + low))
    novelty = stable[:, None] * (1 - _H) + (1 - stable[:, None]) * _H
    old, new = likelihood @ _ORIGINAL, likelihood @ _NEW
    emission = (
        old[..., None] * (1 - novelty[:, None]) + new[..., None] * novelty[:, None]
    )
    emission = emission.reshape(32, 256, 6, 3)
    mix = np.eye(3) * (63 / 64) + 1 / 192
    weights = np.full((32, 6, 3), 1 / 3)
    rates = np.empty((32, 256, 6))
    for step in range(256):
        # Do not feed this case's noisy reports into its own prior.
        rates[:, step] = weights @ _H
        posterior = weights * emission[:, step]
        weights = (posterior / posterior.sum(-1, keepdims=True)) @ mix
    risk = rates.reshape(_N, 6)
    risk[:, 4] = 0.5
    p = stable[:, None] * (1 - risk) + (1 - stable[:, None]) * risk
    return risk, p[..., None] * _NEW + (1 - p[..., None]) * _ORIGINAL


def _choose(mass, allow_recheck):
    scores = []
    for bit in _ORIGINAL_BIT[: 5 if allow_recheck else 3]:
        branch = (mass @ _BRANCH[bit]).reshape(_N, 4, 2, 4)
        acc = branch.max(axis=3).sum(axis=2)
        scores.append((acc[:, 0] + acc[:, 1:].mean(axis=1)) / 2)
    return _best(np.column_stack(scores))


def replay(prob, count, calibration, h):
    """Verify estimates, third probes and predictions without reading hidden labels."""
    _validate(prob, count, calibration, h)
    np.testing.assert_array_equal(h["probe"][..., 0], 2, err_msg="probe 0")
    np.testing.assert_array_equal(h["probe"][..., 1], 3, err_msg="probe 1")
    solo = h["answer"][:, 0, :2]
    if not (h["answer"][..., :2] == solo[:, None]).all():
        raise ValueError("Inconsistent noisy singleton answers")
    shared, likelihood = _likelihood(calibration, solo)
    risk, prior = _sequence(count, likelihood)
    for name, expected in (("shared", shared), ("risk", risk), ("prior", prior)):
        np.testing.assert_allclose(h[name], expected, rtol=0, atol=_TOL, err_msg=name)

    modes = np.empty((_N, 6, 4), dtype=np.int64)
    compatible = np.ones((_N, 32), dtype=bool)
    for method in range(6):
        rule = prior[:, method] * likelihood[:, method]
        mass = prob[:, _S] * rule[:, _RULE]
        mass /= mass.sum(-1, keepdims=True)
        column = _choose(mass, method not in (1, 5))
        np.testing.assert_array_equal(
            h["probe"][:, method, 2], _PROBES[column], err_msg=f"probe {method}"
        )
        agrees = _ANSWER[_ORIGINAL_BIT[column]] == h["answer"][:, method, 2, None]
        # Only the final answers are necessarily noiseless across methods.
        compatible &= agrees
        if not compatible.any(axis=1).all():
            raise ValueError("Inconsistent exact answers")
        mass *= agrees
        total = mass.sum(axis=-1, keepdims=True)
        if (total <= 0).any():
            raise ValueError("Impossible exact answer")
        mass /= total
        np.testing.assert_allclose(
            h["posterior"][:, method],
            mass.reshape(_N, 4, 8).sum(axis=1),
            rtol=0,
            atol=_TOL,
            err_msg=f"posterior {method}",
        )
        modes[:, method] = _best((mass @ _PROJECT).reshape(_N, 4, 4))
    current, future = modes[..., 0], modes[..., 1:]
    np.testing.assert_array_equal(h["current"], current, err_msg="current")
    np.testing.assert_array_equal(h["future"], future, err_msg="future")
    return current, future
