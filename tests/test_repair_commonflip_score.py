import unittest

import numpy as np
import rtm_repair_commonflip_score as study


class JointReversal(unittest.TestCase):
    def test_cost(self):
        cut = 0.5 - np.sqrt(14) / 18
        out = study.fresh(np.array([0, cut - 1e-7, cut, 0.5]))
        np.testing.assert_allclose(out["calls"], [40 / 7, 40 / 7, 0, 0])
        self.assertLess(out["risk"][0], 0.114)
        self.assertEqual(out["risk"][-1], 0.25)
        self.assertLess(out["afterResponse"].max(), 0.02)

    def test_invariance(self):
        base = study.live.distributions()[0]
        obs = study.live.src.OBS
        c = study.policy.C
        h = study.policy.beliefs(c)
        p = {"h": h, "c": c, "grid": np.unique(h)}
        joint, error = study.mixture(p, obs, base)
        self.assertLess(error.max(), 1e-14)
        np.testing.assert_allclose(joint[-1, 0], joint[-1, 2])
        np.testing.assert_allclose(joint[0, 0], joint[0, 1])
        with self.assertRaises(ValueError):
            study.mixture(p, np.roll(obs, 1, axis=0), base)

    def test_controls(self):
        r = np.full((13, 3, 2, 7, 64), 0.51)
        r[:, 0, :, :2] = 0.52
        r[:, 0, 1, 3] = 0.52
        r[:, 2, 0, 0] = 0.519
        out = study.compare(r, np.arange(128).reshape(64, 2) % 8)
        np.testing.assert_array_equal(out["improved"], [False, True])
        self.assertFalse(out["unique"].any())
