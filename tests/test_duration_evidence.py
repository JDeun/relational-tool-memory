import unittest

import numpy as np
import rtm_carry_online_budget_duration_evidence as study


class EvidenceTest(unittest.TestCase):
    def test_offsets(self):
        rng = np.random.default_rng(3)
        raw = rng.random((2, 2, 8, 4))
        raw[:, 0] -= 1200
        pri = rng.random((3, 8))
        mask = np.ones_like(pri, dtype=bool)
        second = np.tile(np.arange(8) < 4, (3, 1))
        r, a, z, e = study.marginal(raw, pri, mask, second)
        self.assertLess(e, 1e-10)
        raw[1, 0] += 2
        r2, a2, z2, _ = study.marginal(raw, pri, mask, second)
        np.testing.assert_allclose(r2, r + 2, atol=1e-12)
        np.testing.assert_allclose(z2, z, atol=1e-12)
        self.assertGreater(abs(a2 - a).max(), 0.01)
        r3, _, _, _ = study.marginal(raw[::-1], pri, mask, second)
        np.testing.assert_array_equal(r3, -r2)
        with self.assertRaises(ValueError):
            study.marginal(raw, pri, mask, mask)

    def test_no_future(self):
        s = np.array([1, 4, 6, 10, 14, 19, 31, 54])
        count = (1 << np.searchsorted(s, np.arange(64), side="right")).sum()
        raw = np.random.default_rng(5).random((2, 2, count))
        which = np.arange(18) % 4
        args = (which, np.zeros((2, 18), int))
        z, _ = study.observe(raw, s, np.zeros(9, int), *args)
        v, _ = study.observe(raw, s, np.full(9, 128), *args)
        np.testing.assert_array_equal(z[..., :54], v[..., :54])
        self.assertEqual(abs(z[..., :21]).max(), 0)
        self.assertGreater(abs(z - v).max(), 0)
