"""Replay current-block audits using separate and shared binary filters."""

import numpy as np
from rtm_repair_memoquotaaudit_check import TOL, _decision, _observe


def check(audit, posterior, shared, choices):
    """Consume each receipt before deciding, then advance both transport chains."""
    if (
        audit.ndim != 3
        or audit.shape[0] < 1
        or audit.shape[2] != 5
        or audit.dtype.kind not in "iu"
        or not np.isin(audit, (0, 1)).all()
        or not (audit[..., 0] == np.arange(audit.shape[1]) % 2).all()
    ):
        raise ValueError(
            "Expected alternating binary audits starting at transport zero"
        )
    n, count, _ = audit.shape
    grid = n, count + 1
    for values, shape in ((posterior, (*grid, 2)), (shared, grid)):
        if (
            values.shape != shape
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 1).any()
        ):
            raise ValueError("Expected finite probabilities for every decision")
    if (
        choices.shape != (*grid, 2, 6)
        or choices.dtype.kind != "i"
        or not np.isin(choices, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected six signed choices per transport and block")

    common = np.full(n, 0.5)
    separate = np.full((n, 2), 0.5)
    scope = np.full(n, 0.5)
    local = np.zeros((n, 2), dtype=np.int8)
    pooled = np.zeros(n, dtype=np.int8)
    for t in range(count + 1):
        # The last block has no receipt. Do not reuse the previous emission.
        if t < count:
            transport = t % 2
            _, _, flag, past, receipt = audit[:, t].T
            hit = (past ^ flag) == receipt
            pooled = np.where(hit, 1, -1)
            local[:, transport] = pooled
            common, joint_likelihood = _observe(common, hit)
            separate[:, transport], single_likelihood = _observe(
                separate[:, transport], hit
            )
            numerator = scope * joint_likelihood
            scope = numerator / (numerator + (1 - scope) * single_likelihood)

        normal = scope[:, None] * common[:, None] + (1 - scope[:, None]) * separate
        expected = np.stack(
            (
                np.ones_like(local),
                np.zeros_like(local),
                local,
                np.broadcast_to(pooled[:, None], local.shape),
                _decision(normal, 0),
                _decision(normal, 1 / 8),
            ),
            axis=-1,
        )
        np.testing.assert_allclose(
            shared[:, t], scope, atol=TOL, rtol=0, err_msg=f"scope at {t}"
        )
        np.testing.assert_allclose(
            posterior[:, t], normal, atol=TOL, rtol=0, err_msg=f"posterior at {t}"
        )
        np.testing.assert_array_equal(
            choices[:, t], expected, err_msg=f"choices at {t}"
        )
        if t < count:
            common = 1 / 8 + 3 / 4 * common
            separate = 1 / 8 + 3 / 4 * separate
    return True
