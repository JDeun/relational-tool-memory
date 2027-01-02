import unittest

import numpy as np
import rtm_repair_aliasaudit_score as s


class AuditScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = s.src.report()[1]
        cls.out = s.run(cls.p, cls.p["env"])

    def test_fixed(self):
        np.testing.assert_allclose(self.out["risk"][:, 2], 0.08, rtol=0, atol=1e-14)
        np.testing.assert_allclose(self.out["risk"][:, 3], 0.0244 + 0.8 * self.p["env"])
        np.testing.assert_allclose(self.out["calls"][:, 3], 0.18)

    def test_no_peek_and_reset(self):
        for k in (0, 1):
            np.testing.assert_array_equal(
                self.out["calls"][k, :, :32], self.out["calls"][k + 6, :, :32]
            )
            np.testing.assert_allclose(
                self.out["calls"][1 - k, 4, 32:], self.out["calls"][k + 6, 4, 32:]
            )
            self.assertAlmostEqual(
                self.out["calls"][k, 4, 0], self.out["calls"][k, 4, 16]
            )
        self.assertAlmostEqual(
            self.out["risk"][:2, 0].sum() / 2, self.p["value"][0, 0, 0]
        )

    def test_bad_input(self):
        for x in (self.p["env"][:, :63], self.p["env"] * np.nan, self.p["env"] + 1):
            with self.assertRaises(ValueError):
                s.run(self.p, x)
