"""Independent online audit via three binary chains and a scope likelihood ratio."""

import numpy as np

TOL = 1e-12


def _decision(normal, margin):
    action = np.zeros(normal.shape, dtype=np.int8)
    action[normal > 0.5 + margin + TOL] = 1
    action[normal < 0.5 - margin - TOL] = -1
    return action


def _observe(prior, hit):
    """Likelihood contributions for a normal or reversed chain, scaled by eight."""
    normal = prior * np.where(hit, 7, 1)
    reversed_mass = (1 - prior) * np.where(hit, 1, 7)
    evidence = normal + reversed_mass
    return normal / evidence, evidence


def check(audit, posterior, shared, choices):
    """Check every pre-block distribution and decision using only earlier audits."""
    if (
        audit.ndim != 3
        or audit.shape[0] < 1
        or audit.shape[2] != 5
        or audit.dtype.kind not in "iu"
        or not np.isin(audit, (0, 1)).all()
        or not (audit[:, :, 0] == np.arange(audit.shape[1]) % 2).all()
    ):
        raise ValueError(
            "Expected alternating binary audit rows starting at transport zero"
        )
    n, intervals, _ = audit.shape
    grid = n, intervals + 1
    for a, shape, kind in (
        (posterior, (*grid, 2), "f"),
        (shared, grid, "f"),
        (choices, (*grid, 2, 6), "i"),
    ):
        if a.shape != shape or a.dtype.kind != kind or not np.isfinite(a).all():
            raise ValueError("Invalid filter result dimensions, dtype or finiteness")

    common = np.full(n, 0.5)
    separate = np.full((n, 2), 0.5)
    log_odds = np.zeros(n)
    local = np.zeros((n, 2), dtype=np.int8)
    pooled = np.zeros(n, dtype=np.int8)
    for tick in range(intervals + 1):
        scope = np.exp(-np.logaddexp(0, -log_odds))
        normal = separate + scope[:, None] * (common[:, None] - separate)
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
            shared[:, tick], scope, atol=TOL, rtol=0, err_msg=f"scope at {tick}"
        )
        np.testing.assert_allclose(
            posterior[:, tick], normal, atol=TOL, rtol=0, err_msg=f"forecast at {tick}"
        )
        np.testing.assert_array_equal(
            choices[:, tick], expected, err_msg=f"actions at {tick}"
        )
        if tick == intervals:
            break

        # Incorporate this audit only after checking the prediction it follows.
        transport = tick % 2
        _, _, flag, past, receipt = audit[:, tick].T
        hit = (past != flag) == receipt
        pooled = np.where(hit, 1, -1)
        local[:, transport] = pooled
        common, common_likelihood = _observe(common, hit)
        separate[:, transport], local_likelihood = _observe(separate[:, transport], hit)
        log_odds += np.log(common_likelihood / local_likelihood)
        # Both independent chains advance, even the one that was not observed.
        common = 1 / 8 + 3 / 4 * common
        separate = 1 / 8 + 3 / 4 * separate
    return True
