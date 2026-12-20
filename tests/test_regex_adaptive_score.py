import unittest

import numpy as np
import rtm_regex_adaptive_score as s


class TestAdaptiveScore(unittest.TestCase):
    def test_preregistered_competitors(self):
        loss = np.full((2, 3, 16, 5, 16), 0.002)
        loss[:, :, 0, 0] = 0
        loss[:, :, 7, 0] = -0.004
        self.assertTrue(s.analyze(loss)["architecture"].all())
        for j in s.task.PRIMARY_CONTROLS:
            trial = loss.copy()
            trial[0, 2, j, 0] = 0.000999
            self.assertEqual(s.analyze(trial)["architecture"].sum(), 5)
        with self.assertRaises(ValueError):
            s.analyze(loss[:, :, :15])

    def test_forced_controls_and_information(self):
        with np.load(s.DEST.with_suffix(".npz")) as v:
            self.assertEqual(v["mask"].sum(), 1361)
            self.assertEqual(v["forecast"].shape, (2, 3, 16, 5, 2048, 3, 2))
            expected = np.square(v["forecast"] - v["truth"]).sum(-1) / 2
            risk = np.einsum("...ij,ij->...i", expected, v["law"]) + v["price"]
            np.testing.assert_allclose(risk, v["loss"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                risk[..., v["mask"]].mean(-1), v["novel"], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                risk.reshape(*risk.shape[:-1], 4, 512).mean(-1),
                v["family"],
                atol=1e-12,
                rtol=0,
            )
            diff = risk[1, 1, 15, 0] - risk[1, 1, 0, 0]
            se = (
                sum(np.var(part, ddof=1) / 512 for part in np.split(diff, 4))
            ) ** 0.5 / 4
            self.assertAlmostEqual(v["se"][1, 1, 15, 0], se)
            np.testing.assert_array_equal(
                v["price"][:, :, :, 0], v["price"][:, :, :, -1]
            )
            self.assertEqual(v["price"][:, :, :, 1].max(), 0)
            self.assertEqual(v["price"][:, :, :, 2:4].min(), 0.04)
            np.testing.assert_array_equal(
                v["truth"], np.tile([[0, 0], [1, 0], [1, 1]], (2048, 1, 1))
            )
            f = v["forecast"]
            np.testing.assert_array_equal(np.ptp(f[:, :, :, 1], axis=-2), 0)
            np.testing.assert_array_equal(f[:, :, :, 2, :, 1], f[:, :, :, 2, :, 2])
            np.testing.assert_array_equal(f[:, :, :, 3, :, 0], f[:, :, :, 3, :, 1])

    def test_tests_and_targets_distinct(self):
        x, check = s.probes.run_checks(8)
        y, truth = s.targets(8)
        self.assertFalse(set(x.flat) & set(y.flat))
        np.testing.assert_array_equal(check, truth)
