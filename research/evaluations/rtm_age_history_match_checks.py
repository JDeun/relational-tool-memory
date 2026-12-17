"""Verify exact collapse of posterior mixtures after receiving a match or mismatch."""

import unittest

import numpy as np
import rtm_age_history_match as test

audit = test.audit


class Match(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(1151)
        x = audit.evidence(np.exp(rng.normal(0, 3, (32,))))
        obs = test.cases(x[:16])
        post, p, choices = test.decide(audit.PRIOR, obs)
        trial = np.arange(17)
        for chosen in choices.values():
            same = chosen != trial
            state = test.combine(post, p, chosen, same)
            weights = p * ((trial != chosen[:, None]) == same[:, None])
            weights /= weights.sum(1, keepdims=True)
            np.testing.assert_allclose(
                state[~same],
                np.broadcast_to(post[0, 0], state[~same].shape),
                rtol=0,
                atol=1e-12,
            )
            hidden = post.copy()
            for z in x[16:]:
                np.testing.assert_allclose(
                    (state * test.N).sum(-1),
                    (weights * (hidden * test.N).sum(-1)).sum(-1),
                    rtol=0,
                    atol=1e-12,
                )
                hidden, ll, _ = audit.replay(hidden, np.broadcast_to(z, (17, 17, 1, 2)))
                weights *= np.exp(ll)
                weights /= weights.sum(1, keepdims=True)
                state = audit.replay(state, np.broadcast_to(z, (17, 1, 2)))[0]

    def test_undamaged(self):
        x = audit.evidence(np.ones(16))
        post, p, c = test.decide(audit.PRIOR, test.cases(x))
        np.testing.assert_allclose(p[:, 0], 0.5, atol=1e-12, rtol=0)
        np.testing.assert_allclose(p[:, 1:], 1 / 32, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(c["variance"], np.ones(17))
        np.testing.assert_allclose(
            post, np.broadcast_to(audit.PRIOR, post.shape), rtol=0, atol=1e-12
        )
