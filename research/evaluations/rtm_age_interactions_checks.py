"""R1061. Verify order truncation and evidence withdrawal independently of labels."""

import unittest

import numpy as np
import rtm_age_interactions as study


class OrdersTest(unittest.TestCase):
    def test_orders_and_retraction(self):
        t = np.arange(64)
        steps = np.arange(8) * 8
        mask = np.arange(256)[:, None]
        p = (
            0.25
            + 0.1 * ((mask & 1) > 0)
            + 0.2 * ((mask & 3) == 3) * (t >= 8)
            - 0.1 * ((mask & 7) == 7) * (t >= 16)
        )
        raw, err = study.orders(p[None], steps[None])
        self.assertLess(err, 1e-12)
        np.testing.assert_allclose(raw[0, 1], 0.35)
        np.testing.assert_allclose(raw[0, 2], 0.35 + 0.2 * (t >= 8))
        np.testing.assert_allclose(raw[0, 3], 0.35 + 0.2 * (t >= 8) - 0.1 * (t >= 16))
        z = study.transform(p[None])
        for i in range(8):
            keep = (np.arange(256) & (1 << i)) == 0
            np.testing.assert_allclose(
                z[:, keep].sum(1), p[255 - (1 << i)][None], atol=1e-12
            )
        p[-1, 0] = 0.9
        with self.assertRaises(AssertionError):
            study.orders(p[None], steps[None])

    def test_paired_resampling(self):
        for shape, paired in (((2, 4, 8, 2, 64), True), ((4, 2, 8, 64), False)):
            d = np.full(shape, 0.001)
            stats = study.compare(d, paired)
            self.assertTrue(stats["pass"])
            np.testing.assert_allclose(stats["bounds"], 0.001)
            self.assertFalse(study.compare(-d, paired)["pass"])
