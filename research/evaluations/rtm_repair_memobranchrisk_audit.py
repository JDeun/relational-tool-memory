"""Reconstruct branch decisions without reading any diagnostic or test answers."""

from itertools import product

import numpy as np

_TOL = 1e-12


def _audit_mass():
    # Each path has two equiprobable starting regimes, a transition in
    # fiftieths and five independent observations measured in tenths.
    counts = np.zeros((2, 4, 2, 2), dtype=np.int64)
    for env, changes in enumerate((1, 25)):
        for old, new in product((1, 9), repeat=2):
            transition = changes if old != new else 50 - changes
            for bits in product((0, 1), repeat=5):
                weight = transition
                for p, hit in zip((old, old, old, new, new), bits, strict=True):
                    weight *= p if hit else 10 - p
                counts[env, sum(bits[:3]), bits[3], bits[4]] += weight
    return counts / (2 * 50 * 10**5)


def _observations(scores, states, choice, table):
    if (
        scores.shape != (2, 128, 2, 8, 8, 8)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
        or not np.array_equal(scores[:, :, 0, :, 7], scores[:, :, 1, :, 7])
    ):
        raise ValueError("Expected finite scores and reply-independent noCheck")
    if (
        states.shape != (2, 128, 8)
        or states.dtype.kind not in "iu"
        or not (np.sort(states, axis=-1) == np.arange(8)).all()
        or choice.shape != (2, 128)
        or choice.dtype.kind not in "iu"
        or not ((0 <= choice) & (choice < 8)).all()
    ):
        raise ValueError("Invalid canonical states or chosen probe")
    if table.shape != (2, 128, 3, 8, 26) or table.dtype.kind != "b":
        raise ValueError("Expected binary actions for three branches and 26 readers")
    selected = states == choice[..., None]
    probe = scores[:, :, 0, :, 7][selected].reshape(2, 128, 8).astype(np.float64)
    unnorm = np.exp(probe - probe.max(axis=-1, keepdims=True))
    prior = unnorm / unnorm.sum(axis=-1, keepdims=True)

    q = states >= 4
    main = states % 4 >= 2
    partner = states % 2 == 1
    paired = main == partner
    outcome = np.stack(
        (~q, q, ~main, main, ~partner, partner, ~paired, paired), axis=-1
    )
    reported = outcome[selected].reshape(2, 128, 8)
    # Score a branch only when *all* unseen actions agree with a candidate.
    same = table[..., None] == outcome[:, :, None, :, None, :]
    perfect = (same | selected[:, :, None, :, None, None]).all(axis=3)
    return prior, outcome, reported, perfect


def audit(scores, states, choice, table, h):
    """Verify the prior, latent law, posterior rule and ordered branch decisions."""
    prior, outcome, predicted, perfect = _observations(scores, states, choice, table)
    mass = _audit_mass()
    rule = np.empty((2, 2, 128, 4, 2, 2), dtype=np.uint8)
    route = np.empty((*rule.shape, 26), dtype=np.uint8)
    for env, old, fresh, report in np.ndindex(2, 4, 2, 2):
        wrong, right = mass[env, old, fresh]
        joint = prior * np.where(predicted == report, right, wrong)
        post = joint / joint.sum(axis=-1, keepdims=True)
        first = (post >= post.max(axis=-1, keepdims=True) - _TOL).argmax(axis=-1)
        rule[env, :, :, old, fresh, report] = first

        reward = np.einsum("mwbck,mwk->mwbc", perfect, post)
        near = reward >= reward.max(axis=2, keepdims=True) - _TOL
        follow, flip = 1 + report, 2 - report
        route[env, :, :, old, fresh, report] = np.where(
            near[:, :, 0], 0, np.where(near[:, :, follow], follow, flip)
        )

    expected = {
        "prior": prior,
        "outcome": outcome,
        "mass": mass,
        "route": route,
        "mapRule": rule,
    }
    for name, original in expected.items():
        saved = np.asarray(h[name])
        if saved.shape != original.shape or saved.dtype != original.dtype:
            raise AssertionError(f"Invalid shape or dtype for {name}")
        if original.dtype.kind == "f":
            np.testing.assert_allclose(saved, original, rtol=0, atol=_TOL, err_msg=name)
        else:
            np.testing.assert_array_equal(saved, original, err_msg=name)
    return expected
