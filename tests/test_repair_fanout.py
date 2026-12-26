"""Test route coverage, paired controls and scope rejection on synthetic paths."""

import unittest

import numpy as np
import rtm_repair_fanout_audit as audit
import rtm_repair_fanout_predict as pred
from rtm_repair_fanout_decision import decide
from rtm_repair_fanout_paths import contrasts


class Fanout(unittest.TestCase):
    def test_route_support(self):
        maps = pred.src.MAPS
        self.assertEqual(len(set(map(tuple, maps))), 256)
        pre = pred.prior()
        np.testing.assert_allclose(pre.sum(-1), 1)
        self.assertTrue((pre > 0).all())
        idx = np.where((maps == [0, 1, 0, 1]).all(1))[0][0]
        self.assertGreater(pre[1, idx], pre[0, idx])
        a, b, c, d = pred.src.sets()
        self.assertEqual([len(x) for x in (a, b, c, d)], [20, 12, 80, 4])
        for j, pool in enumerate([a, b, c, d]):
            self.assertTrue(all(len(set(row)) == [4, 3, 2, 1][j] for row in pool))

    def test_independent_audit(self):
        rng = np.random.default_rng(21)
        x = rng.integers(2, size=(2, 3, 28, 4), dtype=np.int8)
        flips = rng.integers(-1, 4, size=(5, 2, 3, 28), dtype=np.int8)
        reply = rng.integers(2, size=flips.shape, dtype=np.int8)
        prior = pred.prior()
        codes, top, last = pred.replay(x, flips, reply, prior)
        audited = audit.check(x, flips, reply, codes, prior)
        np.testing.assert_array_equal(audited["mismatch"], 0)
        reply[..., 9] ^= 1
        altered, confidence, other = pred.replay(x, flips, reply, prior)
        np.testing.assert_array_equal(altered[..., :10, :], codes[..., :10, :])
        np.testing.assert_array_equal(confidence[..., :10], top[..., :10])
        self.assertTrue((last != other).any())

    def test_contrasts(self):
        a = np.zeros((2, 6, 5, 6, 12))
        a[0, 5, 1] = 0.6
        a[0, 5, 4] = 0.9
        a[0, 2, 2] = 0.1
        a[1, 4, 2] = 0.5
        m, s = contrasts(a)
        np.testing.assert_allclose(m.mean((-1, -2)), [0.3, 0.9, 0.25, 0.9, 0, 0, 0.5])
        np.testing.assert_array_equal(s[0, 1], -0.5)
        np.testing.assert_array_equal(s[1], 0)

    def test_reject_general_only(self):
        main = np.array([-0.005, 0.20, -0.01, -0.01, -0.01, -0.01, 0.01])
        limits = np.stack([main - 0.005, main + 0.005])
        stress = np.full((2, 4), -0.01)
        self.assertTrue(decide(main, limits, stress)["general"])
        stress[1, 3] = -0.011
        self.assertFalse(decide(main, limits, stress)["general"])
        self.assertTrue(decide(main, limits, stress)["scoped"])
        limits[0, 6] = 0
        self.assertFalse(decide(main, limits, stress)["scoped"])
