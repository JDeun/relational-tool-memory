import unittest

import numpy as np
import rtm_repair_twinrisk_policy as p


class Twins(unittest.TestCase):
    def test_matched_disagreement(self):
        law, estimate = p.calibrate()
        np.testing.assert_allclose(law.sum(1), 1)
        counts = np.stack([law[:, p.COUNT[:, 0] == i].sum(1) for i in range(17)], -1)
        np.testing.assert_allclose(counts, np.broadcast_to(counts[0], counts.shape))
        self.assertGreater(estimate[16], estimate[0])
        self.assertAlmostEqual(estimate[-1], 0.2)

    def test_original_policy(self):
        q = np.random.default_rng(7222).random((4, 16))
        q[:, :2] = [0, 1]
        m = np.tile(
            p.old.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (1, 1, 1, 16),
        )
        copy = np.linspace(0, 1, 17)
        f = p.decide(q, m, copy)
        old = p.old.states(q, m, np.stack([copy, copy]))
        np.testing.assert_array_equal(
            f["state"][..., 1, :], old[p.COUNT[:, 0], ..., 6, :]
        )
        np.testing.assert_array_equal(
            f["state"][..., 0, :], old[p.COUNT[:, 0], ..., 3, :]
        )
        with self.assertRaises(ValueError):
            p.decide(q, m, copy[:-1])
