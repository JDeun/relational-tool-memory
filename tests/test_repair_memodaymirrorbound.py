"""Finite targeting bounds under independent and structured changes."""

import unittest

import numpy as np
from rtm_repair_memodaymirrorbound_data import laws, read
from rtm_repair_memodaymirrorbound_score import integrate


class TargetBound(unittest.TestCase):
    def test_fair_independent_and_mixed_support(self):
        group = np.arange(7) % 2 == 0
        for count in range(8):
            a = laws(np.arange(7) < count, group, np.arange(7) < 4)
            np.testing.assert_allclose(a.sum(-1), 1, rtol=0, atol=1e-12)
            self.assertEqual(np.count_nonzero(a[2]), 2**count)
            r = integrate(a[None], np.full((1, 128), -1, np.int8))[0]
            np.testing.assert_allclose(r[2, 1], (7 - count) / 14, atol=1e-12)
            np.testing.assert_allclose(r[2, 0], min(1, (8 - count) / 7), atol=1e-12)
            np.testing.assert_array_equal(r[:, 2:], 0)

    def test_published(self):
        self.assertTrue(read(9410)["reproduced"])
        r = read(9409)
        self.assertEqual(r["count"][0], sum(r["count"][1:]))
        self.assertTrue((r["metrics"][..., 1] <= 0.5 + 1e-12).all())
