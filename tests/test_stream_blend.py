import unittest

import numpy as np
import rtm_carry_online_budget_stream_blend as study


class TestPartialTrust(unittest.TestCase):
    def test_direct_scoring(self):
        rng = np.random.default_rng(88)
        pred = rng.random((3, 17, 12))
        pred[:, 0] = pred[:, 10]
        use = np.arange(12) % 2 == 0
        for y in (0.0, 1.0):
            scores, err = study.measure(pred, use, y)
            self.assertLess(err, 1e-14)
            p, o = pred[:, 10], pred[:, 11]
            expected = study.curvature(p, o, use)
            np.testing.assert_array_equal(scores[:, 14:], expected)
            for x, z in ((0.0, 0.75), (0.4, 0.7), (0.5, 0.5), (1.0, 1.0)):
                mixed = o + np.where(use, x, z) * (p - o)
                old = np.zeros((3, 12, 16))
                old[:, :, [11, 10, 0, 8]] = scores[:, [8, 9, 11, 12]].transpose(0, 2, 1)
                got = study.evaluate(old, expected.transpose(0, 2, 1), (x, z))
                np.testing.assert_allclose(
                    got, (pred[:, 13] - y) ** 2 - (mixed - y) ** 2, atol=1e-14
                )
            self.assertTrue((scores[:, 0] >= scores[:, 13] - 1e-14).all())

    def test_switch_column_contract(self):
        pred = np.random.default_rng(633).random((3, 17, 9))
        pred[:, 0] = pred[:, 10]
        y = np.arange(9) % 2
        scores, _ = study.measure(pred, y > 0, y)
        for key in ("first", "odds", "prior", "F"):
            orig = pred[:, study.switch.NAMES.index(key)]
            np.testing.assert_allclose(
                scores[:, study.NAMES.index(key)],
                (pred[:, 13] - y) ** 2 - (orig - y) ** 2,
            )

    def test_degenerate(self):
        same = np.full((3, 17, 4), 0.5)
        scores, _ = study.measure(same, np.ones(4, bool), np.arange(4) % 2)
        np.testing.assert_array_equal(scores, 0.0)
        with self.assertRaises(ValueError):
            study.evaluate(None, None, (1.1, 0.4))
