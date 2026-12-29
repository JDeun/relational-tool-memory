import unittest

import numpy as np
import rtm_repair_memodaydory_greenbriartern as j


class TestMatrix(unittest.TestCase):
    def test_case(self):
        model, _, _ = j.fit(154456001, False, 128)
        for k in j.m.CASES:
            v = j.trial(154456100 + k, k, model, 32)
            self.assertLess(v["error"], 2e-12)

    def test_transform(self):
        a = np.arange(12.0).reshape(1, 2, 6)
        f = j.features(a, a / 2)
        np.testing.assert_array_equal(f[:, :, :2], 2 * f[:, :, 2:])

    def test_blocks(self):
        rng = np.random.default_rng(154456301)
        v = rng.random((256, 2, 6))
        p = rng.random((256, 9))
        end = (v, v * 0.2, v * 0.8)
        for left, right in zip(j.relation(end, p), j.relation(end, p, True)):
            np.testing.assert_allclose(left, right, atol=1e-11)
        np.testing.assert_allclose(j.gains(end, p, np.zeros((256, 2))), 0, atol=1e-13)
