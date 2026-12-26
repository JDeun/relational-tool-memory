import unittest

import numpy as np
import rtm_repair_conflictaudit_policy as p


class Inspect(unittest.TestCase):
    def test_indistinguishable(self):
        joint, obs = p.observation()
        np.testing.assert_allclose(obs[0], obs[1])
        np.testing.assert_allclose(joint[:, 1] - joint[:, 2], [0.30, -0.30])

    def test_coverage(self):
        for k in range(1, 5):
            for rate in (0, 0.365, 1):
                d = p.allocated(k, rate)
                np.testing.assert_allclose(d.sum(1), 1)
                self.assertAlmostEqual(d[1] @ np.arange(k + 1), k * rate)
                self.assertGreaterEqual(
                    d[0] @ np.arange(k + 1), d[2] @ np.arange(k + 1)
                )
        with self.assertRaises(ValueError):
            p.allocated(5, 0.5)

    def test_no_information(self):
        d = p.law()
        a = p.decide(d)
        mask = d["states"][:, 1] == 0
        self.assertTrue((a[mask] == 0.5).all())
        self.assertTrue((a[:, -1, -1] == 0.5).all())
        for k, m in d["states"][:, :2]:
            ix = (d["states"][:, :2] == [k, m]).all(1)
            np.testing.assert_allclose(d["likelihood"][ix].sum(0), 1)

    def test_reversal(self):
        d = p.law(True)
        self.assertTrue((d["conditional"][-1] == 1).all())
