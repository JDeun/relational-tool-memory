import unittest

import numpy as np
import rtm_carry_online_budget_repair_common as run


class TestCommon(unittest.TestCase):
    def test_shared_decision(self):
        rng = np.random.default_rng(173)
        gain = rng.normal(size=(3, 9, 4, 7))
        p = rng.random((4, 7, 3))
        move = rng.integers(1, 3, p.shape)
        for r in (0.01, 0.1):
            out, delta = run.corrected(gain, p, move, r)
            old, _ = run.base.differences(gain, p[None], move[None])
            weights = np.array([1 - r, r / 2, r / 2])
            np.testing.assert_allclose(
                delta, np.einsum("i,ijkl->jkl", weights, old[:, 0])
            )
            np.testing.assert_allclose(
                out - delta, np.einsum("i,ijkl->jkl", weights, gain)
            )

    def test_paired_bootstrap(self):
        x = np.random.default_rng(12).normal(size=(2, 4, 4, 2, 2, 2, 8))
        x[..., 1, :] = x[..., 0, :]
        x[..., 0] = 3.0
        m, se, valid, c = run.bootstrap(x, 150)
        self.assertGreater(c, 0)
        self.assertFalse(valid[..., 0].any())
        np.testing.assert_array_equal(m[..., 0, :], m[..., 1, :])
        np.testing.assert_array_equal(se[..., 0, :], se[..., 1, :])
