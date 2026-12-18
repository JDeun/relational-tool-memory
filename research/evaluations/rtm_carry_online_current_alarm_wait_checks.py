"""R2321–2324. Deterministic waiting objective and equal treatment of controls."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_wait_score as run


class Waiting(unittest.TestCase):
    def test_no_signal(self):
        z = np.zeros((128, 9, 3))
        r = np.ones((128, 9, 4))
        result = run.fit.fit(z, r)
        np.testing.assert_array_equal(result["shift"], np.zeros(3))
        self.assertFalse(result["se"].any())
        self.assertEqual(len(result["grid"]), 729)

    def test_boundary_and_late_reward(self):
        z = np.full((128, 9, 3), 0.25)
        r = np.zeros((128, 9, 4))
        r[..., 1] = np.arange(128)[:, None]
        d = run.fit.fit(z, r)
        np.testing.assert_array_equal(d["shift"], [-0.5, 0, 0])
        self.assertTrue((d["choices"] == 1).all())
        ix = int(d["selected"])
        self.assertAlmostEqual(d["mean"][ix], 63.5)
        self.assertAlmostEqual(
            d["se"][ix], np.std(np.arange(128), ddof=1) / np.sqrt(128)
        )

    def test_common_shift(self):
        rng = np.random.default_rng(232401)
        z = rng.normal(size=(4, 2, 9, 3))
        shift = np.array([-0.75, 0.0, 0.0])
        extra, _ = run.policy(shift, z[2])(z, z[3])
        np.testing.assert_array_equal(extra["waitDirect"], extra["waitMixed"])
        np.testing.assert_array_equal(extra["waitMLP"], extra["waitRotate"])
        np.testing.assert_array_equal(extra["waitOff"], run.old.decisions(z[1] + shift))
