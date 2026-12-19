"""Checks for a past-maximum policy restricted to actionable requests."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_withhold_resume as resume


class Reuse(unittest.TestCase):
    def test_irrelevant_ignored(self):
        p = np.array([1.0, 0.1, 0.7, 1.0, 0.3, 0.9, 0.1])
        valid = np.array([False, True, True, False, True, True, True])
        np.testing.assert_array_equal(
            resume.irreversible(p, valid), [1.0, 0.1, 0.7, 1.0, 0.7, 0.9, 0.9]
        )

    def test_prefix(self):
        rng = np.random.default_rng(280901)
        a = rng.random((10, 9, 64))
        valid = rng.random(a.shape) < 0.3
        expected = a.copy()
        for i, j in np.ndindex(10, 9):
            peak = 0.0
            for t in range(64):
                if valid[i, j, t]:
                    peak = max(peak, a[i, j, t])
                    expected[i, j, t] = peak
        np.testing.assert_array_equal(resume.irreversible(a, valid), expected)
        a[..., 32:] = 1.0
        valid[..., 32:] = True
        np.testing.assert_array_equal(
            resume.irreversible(a, valid)[..., :32], expected[..., :32]
        )

    def test_idempotence(self):
        a = np.array([0.0, 0.3, 0.1, 0.2, 1.0, 0.5, 0.9])
        valid = np.ones(len(a), dtype=bool)
        p = resume.irreversible(a, valid)
        np.testing.assert_array_equal(resume.irreversible(p, valid), p)
        self.assertTrue((p >= a).all())
        np.testing.assert_array_equal(p[4:], 1.0)


if __name__ == "__main__":
    unittest.main()
