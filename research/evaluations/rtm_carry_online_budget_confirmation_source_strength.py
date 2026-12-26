"""R5636. Fixed attenuation of a high-risk forecast before a possible recheck."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_policy as policy

LAMBDAS = (1.0, 0.5, 0.0)
FIELDS = (
    "current",
    "selectedWithCost",
    "probeMass",
    "selected",
    "randomWithCost",
    "alwaysWithCost",
)
CALIBRATION = ("A", "B", "lambda", "minimum")


def _score(laws, p, fitted, actual, cost):
    # The policy sees one attenuated forecast per observation. The hidden
    # path and the true extra-bit probabilities enter only when scoring.
    trace = policy._trace(p, fitted, cost)
    probe = trace[:, 1]
    y = np.arange(2)
    before = (p[:, None] - y) ** 2
    after = (trace[:, 2, None] - y) ** 2 * (1 - actual) + (
        trace[:, 3, None] - y
    ) ** 2 * actual

    def expectation(values):
        return (laws * values[:, None, :]).sum((0, 2))

    risk = expectation(before)
    always = expectation(after) + cost
    selected = expectation(np.where(probe[:, None] > 0, after, before))
    rate = expectation(probe[:, None])
    # Equal-budget random checking cannot condition on the true path.
    random = (1 - rate[0]) * risk + rate[0] * always
    return np.stack(
        (risk, selected + cost * rate, rate, selected, random, always), axis=1
    )


def measure(joint, p, fitted, actual, cost):
    """Return fixed-policy scores and separate oracle calibration diagnostics.

    Scores have axes lambda, population then each path, field. Calibration
    has axes population then each path, field. Its optima minimize pre-probe
    Brier only and are never used to choose actions.
    """
    joint, p, actual = (np.asarray(v, dtype=float) for v in (joint, p, actual))
    if (
        p.ndim != 1
        or joint.ndim != 3
        or joint.shape[0] != len(p)
        or joint.shape[1:] not in ((3, 2), (5, 2))
        or not ((p >= 0) & (p <= 1)).all()
        or not (joint >= 0).all()
        or not abs(joint.sum() - 1) < 1e-12
        or not (joint.sum((0, 2)) > 0).all()
        or actual.shape != (2,)
        or not ((0 <= actual) & (actual <= 1)).all()
        or not 0 <= cost < 1
    ):
        raise ValueError("Invalid observation law, forecasts, reply rates or cost")
    weight = joint.sum((0, 2))
    laws = np.concatenate(
        (joint.sum(axis=1, keepdims=True), joint / weight[None, :, None]), axis=1
    )
    delta = p - 0.5
    scores = np.stack(
        [
            _score(laws, p if value == 1 else 0.5 + value * delta, fitted, actual, cost)
            for value in LAMBDAS
        ]
    )

    # R(lambda) = E[(lambda * delta - (Y - 1/2))^2].
    a = (delta**2) @ laws.sum(-1)
    b = 0.5 * (delta @ (laws[:, :, 1] - laws[:, :, 0]))
    optimum = np.clip(np.divide(b, a, out=np.zeros_like(b), where=a > 0), 0, 1)

    def quadratic(value):
        return 0.25 - 2 * value * b + value**2 * a

    minimum = quadratic(optimum)
    np.testing.assert_allclose(
        scores[..., 0], quadratic(np.array(LAMBDAS)[:, None]), rtol=0, atol=1e-12
    )
    # Verify even the diagnostic, path-specific optima directly against labels.
    pred = 0.5 + delta[:, None] * optimum
    risk = (laws * (pred[:, :, None] - np.arange(2)) ** 2).sum((0, 2))
    np.testing.assert_allclose(minimum, risk, atol=1e-12, rtol=0)
    np.testing.assert_allclose(scores[:, 0], weight @ scores[:, 1:], rtol=0, atol=1e-12)
    return scores, np.stack((a, b, optimum, minimum), axis=1)
