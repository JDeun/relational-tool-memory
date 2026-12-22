import unittest

import numpy as np
import rtm_repair_memoretrust_policy as p


class TrustLaw(unittest.TestCase):
    def test_initial(self):
        d = p.policy()
        np.testing.assert_array_equal(d["state"][..., 0, 1], 1)
        np.testing.assert_allclose(d["state"][0, 0, 0, 0, 1], [0.15, 0.75, 0.1])
        np.testing.assert_allclose(d["state"][0, 0, 1, 0, 1], [0.1, 0.75, 0.15])
        np.testing.assert_allclose(d["state"][:, :, 0], d["state"][:, :, 1, ..., ::-1])
        self.assertTrue((d["state"] >= 0).all())

    def test_prefix(self):
        d = p.policy()["state"]
        for j, span in enumerate(p.PERIODS):
            np.testing.assert_allclose(
                d[:, j, :, :, : span + 1], d[:, 0, :, :, : span + 1]
            )
        self.assertGreater(abs(d[:, 1, :, :, 33] - d[:, 0, :, :, 33]).max(), 0.001)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            p.law(np.ones((1, 3)) * 1.01, np.zeros((1, 3)), 6)
