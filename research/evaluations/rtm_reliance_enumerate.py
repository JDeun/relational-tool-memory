"""R5947. Verify paid and skipped risks by enumerating both observed reports."""

import numpy as np


def _prob(a, shape):
    if (
        a.shape != shape
        or a.dtype.kind != "f"
        or not np.isfinite(a).all()
        or a.min() < -1e-14
        or a.max() > 1 + 1e-14
    ):
        raise ValueError(f"Expected finite probabilities of shape {shape}")
    return a.astype(float, copy=False)


def _enumerate(prior, conditional, weight, paid, estimate, truth, mass):
    # The inspected position is excluded from its own three scored targets.
    others = [[j for j in range(4) if j != i] for i in range(4)]
    y = truth[:, others].astype(float)
    before = ((prior - y) ** 2).mean(axis=-1)
    uninformative = (estimate == 0.5)[:, :, None, None]
    result = np.zeros((7, 2, 5, 24))
    for report in (0, 1):
        # True denotes message zero. Condition on what the checker said and
        # attach mass according to whether that statement was actually false.
        wrong = truth != (report == 0)
        probability = np.where(
            wrong, mass[:, :, 1, None, None], mass[:, :, 0, None, None]
        )
        w = weight[..., report, None]
        forecast = w * conditional[:, :, 0] + (1 - w) * conditional[:, :, 1]
        after = np.mean((forecast - y) ** 2, axis=-1)
        checked = np.where(uninformative, before, after) + 0.04 / 3
        for rule, cost in enumerate((np.where(paid, checked, before), checked)):
            # Sum over all ordered histories and average the four distinct
            # inspection positions. The five worlds remain separate.
            result[:, rule] += np.einsum("whti,phti->pwt", probability, cost) / 4
    return result


def check(v, truth, mass, tool):
    """Check each model and arm separately, returning the maximum absolute error."""
    truth, mass, tool = map(np.asarray, (truth, mass, tool))
    prior, conditional, weight, mask, estimate = (
        np.asarray(v[k]) for k in ("prior", "conditional", "weight", "mask", "estimate")
    )
    if truth.shape != (24, 4) or truth.dtype != bool:
        raise ValueError("Expected boolean message-zero targets")
    if prior.ndim != 5 or prior.shape[0] != 2 or not prior.shape[1]:
        raise ValueError("Expected two models and at least one arm")
    arms = prior.shape[1]
    if (
        prior.shape != (2, arms, 24, 4, 3)
        or conditional.shape != (2, arms, 24, 4, 2, 3)
        or mask.shape != (2, arms, 7, 256, 24, 4)
        or mask.dtype != bool
        or weight.shape != (*mask.shape, 2)
        or tool.shape != (2, arms, 7, 2, 5, 24)
        or tool.dtype.kind != "f"
        or not np.isfinite(tool).all()
    ):
        raise ValueError("Invalid policy arrays or tool risks")
    mass = _prob(mass, (5, 256, 2))
    estimate = _prob(estimate, (7, 256))
    if not np.allclose(mass.sum(axis=(1, 2)), 1, atol=1e-13, rtol=0):
        raise ValueError("World masses do not sum to one")
    if mask[:, :, 6].any() or not (estimate[6] == 0.5).all():
        raise ValueError("The skip policy must never buy and must discard reports")
    worst = 0.0
    for index in np.ndindex(2, arms):
        expected = _enumerate(
            _prob(prior[index], (24, 4, 3)),
            _prob(conditional[index], (24, 4, 2, 3)),
            _prob(weight[index], (7, 256, 24, 4, 2)),
            mask[index],
            estimate,
            truth,
            mass,
        )
        error = float(np.max(np.abs(expected - tool[index])))
        if not np.isfinite(error) or error > 1e-12:
            raise ValueError(
                f"Tool risk mismatch for model and arm {index}: {error:.17g}"
            )
        worst = max(worst, error)
    return worst
