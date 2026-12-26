import unittest

import numpy as np
from rtm_repair_memostillprobe_metrics import calibrated, metrics


class StillProbeMetricsTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8362)
        self.group = self.rng.permutation(np.arange(256) % 32)

    def test_primary_weights_and_sensitivities(self):
        for fn, n, weight, index in ((metrics, 11, 0.75, 2), (calibrated, 9, 0.9, 1)):
            with self.subTest(fn=fn):
                s = np.zeros((256, 2, n), dtype=bool)
                s[:, 0, 0] = True
                s[:, 1, 4] = True
                s[:, 0, -1] = True
                z = fn(s, self.group)
                self.assertEqual(z["expected"][0], weight)
                self.assertEqual(z["sensitivity"].shape, (5, n))
                np.testing.assert_array_equal(z["sensitivity"][index], z["expected"])
                np.testing.assert_allclose(
                    z["sensitivity"][:, 4], [0, 0.1, 0.25, 0.5, 1]
                )
                np.testing.assert_allclose(z["delta"], [2 * weight - 1, 0])
                self.assertTrue(z["improved"])
                self.assertFalse(z["internal"])
                self.assertEqual("loss" in z, fn is calibrated)

    def test_calibrated_loss_only_against_keep(self):
        s = np.zeros((256, 2, 9), dtype=bool)
        s[:, :, 0] = True
        s[:, 0, 2] = True
        s[:5, 0, 0] = False
        self.assertTrue(calibrated(s, self.group)["internal"])
        s[5, 0, 0] = False
        z = calibrated(s, self.group)
        self.assertEqual(z["loss"], 6 / 256)
        self.assertGreater(z["delta"][0], 0.02)
        self.assertFalse(z["improved"] or z["internal"])
        s[:, 0, 1], s[:, 0, 2] = True, False
        self.assertTrue(calibrated(s, self.group)["internal"])

    def test_reselect_per_paired_stratified_draw(self):
        for fn, n, seed, weights in (
            (metrics, 11, 836204, [3, 1]),
            (calibrated, 9, 836804, [9, 1]),
        ):
            with self.subTest(fn=fn):
                s = self.rng.random((256, 2, n)) < 0.6
                z = fn(s, self.group)
                np.testing.assert_array_equal(z["counts"], np.count_nonzero(s, axis=0))
                paired = np.stack([s[self.group % 16 == i].mean(0) for i in range(16)])
                draw = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
                draw[:, 1] += 8
                scores = np.average(
                    paired[draw].mean(axis=(1, 2)), axis=1, weights=weights
                )
                internal = scores[:, 0] - np.max(scores[:, 1:5], axis=1)
                direct = scores[:, 0] - np.max(scores[:, 5:], axis=1)
                expected = np.quantile([internal, direct], [0.025, 0.975], axis=1).T
                np.testing.assert_allclose(z["interval"], expected, atol=1e-12, rtol=0)

    def test_reject_malformed_inputs(self):
        with self.assertRaises(ValueError):
            metrics(np.ones((256, 2, 9), dtype=bool), self.group)
        with self.assertRaises(ValueError):
            calibrated(np.ones((256, 2, 9), dtype=int), self.group)
        with self.assertRaises(ValueError):
            calibrated(np.ones((256, 2, 9), dtype=bool), self.group % 16)
