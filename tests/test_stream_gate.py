import unittest

import numpy as np
import rtm_carry_online_budget_stream_gate as gate


class StreamGateTest(unittest.TestCase):
    def test_matches_per_pair_losses(self):
        rng = np.random.default_rng(713)
        h = rng.integers(0, 7, (1, 20, 6))
        b = rng.integers(0, 2, h.shape)
        w = gate.pairs.allocation(rng.integers(0, 3, h.shape))
        p = rng.choice([0.2, 0.5, 0.9], (3, *h.shape))
        z = rng.normal(size=(21, 256, 9))
        mass = gate.compress(h, b, w, p)
        value = gate.weighted(z, mass).sum((1, 2))
        brute = np.zeros_like(value)
        for k in np.ndindex(h.shape):
            obs = z[:, h[k], b[k]]
            allow = p[(slice(None), *k)] >= 0.5
            choices = np.r_[
                np.where(allow[0], obs[gate.SWITCH], obs[13]),
                obs[gate.ALWAYS],
                np.where(allow[1:], obs[0], obs[13]),
            ]
            brute += choices * w[k] / 20
        np.testing.assert_allclose(brute, value, atol=1e-13, rtol=0)

    def test_no_lookahead(self):
        p = gate.pairs.priors(np.array([2.0, -7.0, 5.0, 1.0]))[[0, 1, 3]]
        np.testing.assert_array_equal(p[:, :2], 0.5)
        self.assertTrue((p[:, 2:] < 0.5).all())
