import unittest

import numpy as np
import rtm_repair_memogap_policy as p


class TestCumulative(unittest.TestCase):
    def test_reset(self):
        a = np.array([True, False, False, True, False, False])
        np.testing.assert_array_equal(p.age(a), [0, 1, 2, 0, 1, 2])
        np.testing.assert_array_equal(
            p.privileged(np.array([0, 0, 0, 1, 0, 1]), a), [0, 1, 0, 0, 1, 1]
        )

    def test_information(self):
        rng = np.random.default_rng(38)
        t = rng.integers(0, 4, (8, 64))
        start = rng.integers(0, 4, 8)
        a = p.schedule()
        for k in range(6):
            v = t.copy()
            v[:, ~a[:, k]] ^= 1
            for x, y in zip(
                p.choose(start, t, 0.35), p.choose(start, v, 0.35), strict=True
            ):
                np.testing.assert_array_equal(x[..., k], y[..., k])

    def test_oracle(self):
        a = p.schedule()[:, 0]
        gap = p.age(a)
        np.testing.assert_array_equal(p.privileged(np.zeros(64, int), a), gap == 1)
        self.assertEqual((gap == 1).sum(), 17)
        self.assertEqual((gap == 2).sum(), 15)

    def test_switch(self):
        for k in [25, 32, 39, 64]:
            cause = (np.arange(64) >= k).astype(int)
            a = p.schedule()[:, 0]
            sign = np.where(cause, 1.0, -1.0)
            expected = np.array(
                [sign[i + 1 - d : i + 1].prod() < 0 for i, d in enumerate(p.age(a))]
            )
            np.testing.assert_array_equal(p.privileged(cause, a), expected)
