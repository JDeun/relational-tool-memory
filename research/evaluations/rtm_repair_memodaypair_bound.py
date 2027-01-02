"""R8388. Public-law accuracy and indistinguishability of stable exceptions."""

from itertools import product

import numpy as np


def _audit_oracle(votes, policy):
    """Verify class probabilities, unreachable fallbacks and MAP accuracy."""
    n = len(votes)
    branch_mass = votes[:, :, 0].sum(-1)
    total = branch_mass[:, 0]
    mass = (branch_mass[:, 5:] / total[:, None]).reshape(n, 4, 4)
    np.testing.assert_allclose(policy["mass"], mass, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(votes[:, 1:5].sum(1), votes[:, 0])
    np.testing.assert_array_equal(
        votes[:, 5:].reshape(n, 4, 4, 4, 4).sum(2), votes[:, 1:5]
    )

    day_prob = np.empty_like(votes, dtype=np.float64)
    for k in range(21):
        # A zero-mass subtree inherits the most recent possible posterior.
        if k:
            day_prob[:, k] = day_prob[:, 0 if k <= 4 else 1 + (k - 5) // 4]
        den = branch_mass[:, k, None, None]
        np.divide(votes[:, k], den, out=day_prob[:, k], where=den > 0)
    for stored in policy["p"][..., 9, :]:
        np.testing.assert_allclose(stored, day_prob, atol=1e-7, rtol=0)
        np.testing.assert_array_equal(stored.argmax(-1), day_prob.argmax(-1))

    # Each receipt path can have its own best day for every target.
    hits = votes.max(-1).sum(-1)
    upper = np.stack((hits[:, 5:].sum(1), hits[:, 1:5].sum(1), hits[:, 0]))
    upper = upper / (4 * total)
    np.testing.assert_allclose(policy["ceiling"], upper.mean(1), atol=1e-12, rtol=0)
    return upper


def bound(public, policy):
    """Average 32 latent worlds per history using no realized current account.

    Stages are both probes, first probe, prior. The exception denominator
    counts target SKUs, so a history with multiple exceptions contributes
    once per exception. A zero exception mass leaves exception summaries zero.
    """
    a, h, first, second = (np.asarray(public[k]) for k in ("a", "h", "first", "second"))
    p = np.asarray(policy["p"])
    n = len(h)
    if (
        n == 0
        or a.shape != (n, 4, 8)
        or h.shape != (n, 8)
        or first.shape != (n,)
        or second.shape != (n, 4)
        or any(
            x.dtype.kind not in "iu" or not np.isin(x, np.arange(4)).all()
            for x in (a, h, first, second)
        )
        or (second == first[:, None]).any()
        or p.shape != (2, n, 21, 4, 10, 4)
        or p.dtype.kind != "f"
        or not np.isfinite(p).all()
        or p.min() < 0
    ):
        raise ValueError("Expected a public two-question tree and both forecast panels")
    np.testing.assert_allclose(p.sum(-1, dtype=float), 1, rtol=0, atol=2e-7)
    for key in ("first", "second"):
        if key in policy:
            np.testing.assert_array_equal(policy[key], public[key])
    rows = np.arange(n)
    actions = p.argmax(-1)
    exception = a != h[:, None]
    # Each day matching the historical provider is nine times as likely
    # as a particular exception. A stable provider has three times the
    # mass of a particular alternative. Retention and revocation are equal.
    likelihood = np.where(exception, 1, 9).prod(-1, dtype=np.int64)
    fork_mass = 3 * likelihood.sum(1)
    exceptional = exception[:, :, 4:].sum(2)
    exception_mass = ((likelihood * exceptional).sum(1) / likelihood.sum(1)).sum()
    votes = np.zeros((n, 21, 4, 4), dtype=np.int64)
    hits = np.zeros((2, n, 3, 4, 10), dtype=np.int64)
    special = np.zeros((2, 3, 2, 10), dtype=np.float64)
    unseen = np.zeros((4, 2), dtype=np.float64)
    for old, current, keep in product(range(4), range(4), (False, True)):
        fork = 2 * int(old != current) + int(keep)
        weight = likelihood[:, old] * (3 if old == current else 1)
        conditional = weight / fork_mass
        shifted = exception[:, old]
        outcome = np.where(shifted & keep, h, a[:, current]).astype(np.int64)
        r = outcome[rows, first]
        follow = second[rows, r]
        s = outcome[rows, follow]
        branches = np.column_stack((5 + 4 * r + s, 1 + r, np.zeros_like(r)))
        target = outcome[:, 4:]
        day = target[:, :, None] == np.arange(4)
        votes[rows[:, None], branches] += weight[:, None, None, None] * day[:, None]
        correct = actions[:, rows[:, None], branches] == target[None, :, None, :, None]
        hits[:, :, :, fork] += correct.sum(3) * weight[None, :, None, None]

        # Neither question can expose shared retention if neither SKU was
        # exceptional. Follow the actual response-dependent second question.
        ordinary = ~shifted[rows, first]
        blind = np.column_stack((ordinary, ordinary & ~shifted[rows, follow]))
        unseen[fork] += (conditional * exceptional[:, old]) @ blind
        if old == current:
            local = correct & shifted[None, :, None, 4:, None]
            special[:, :, fork] += np.einsum("n,mnsa->msa", conditional, local.sum(3))

    upper = _audit_oracle(votes, policy)
    by_group = hits.transpose(0, 2, 1, 3, 4) / (
        4 * fork_mass[None, None, :, None, None]
    )
    overall = by_group.mean(3)
    for model in overall:
        np.testing.assert_allclose(model[..., 9], upper, atol=1e-12, rtol=0)
        if np.any(model > upper[..., None] + 1e-12):
            raise AssertionError("A frozen action exceeded the public Bayes bound")

    limit = np.zeros(3)
    if exception_mass > 0:
        special /= exception_mass
        unseen /= exception_mass
        np.testing.assert_allclose(unseen[0], unseen[1], atol=1e-12, rtol=0)
        # On the undistinguished mass the two stable forks yield identical
        # evidence and different target days. Even knowing the old provider
        # cannot raise their paired accuracy above half on that subset.
        limit = 1 - 0.5 * np.array([unseen[0, 1], unseen[0, 0], 1])
        if (special.mean(2) > limit[None, :, None] + 1e-12).any():
            raise AssertionError("An action separated observationally identical forks")
    return {
        "expectedByGroup": by_group,
        "expected": overall.mean(2),
        "ceiling": upper.mean(1),
        "expectedException": special,
        "exceptionMass": np.asarray(exception_mass),
        "unseen": unseen[0].copy(),
        "unseenByFork": unseen,
        "exceptionCeiling": limit,
    }
