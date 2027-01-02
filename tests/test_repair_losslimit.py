import unittest

import numpy as np
import rtm_repair_losslimit_policy as policy
import rtm_repair_losslimit_verify as check


class LimitTest(unittest.TestCase):
    def test_one_marginal_group(self):
        g = np.array([0.3, 0.05, 0.3])
        c = np.array([0.2, 0.15, 0.2])
        y, p = policy.allocate(g, c, 0.1)
        np.testing.assert_allclose(y, [0.25, 0, 0.25])
        self.assertAlmostEqual(p, 1.5)
        self.assertAlmostEqual(y @ c, 0.1)
        self.assertAlmostEqual(y @ g, 0.15)

    def test_reject_unsupported(self):
        with self.assertRaises(ValueError):
            policy.schedule(np.array([0.7, 0.9]), 1)
        with self.assertRaises(ValueError):
            policy.allocate(np.array([1, 2]), np.ones(2), 0.3)
        with self.assertRaises(ValueError):
            policy.allocate(np.ones(2), np.zeros(2), 0.3)

    def test_all_policies(self):
        x = policy.report()[1]
        cert = check.audit(x)
        self.assertLess(cert["errors"].max(), 1e-12)
        self.assertTrue((np.diff(cert["ceiling"], axis=-1) >= -1e-12).all())
        self.assertTrue((x["loss"] <= np.array(policy.BUDGETS)[:, None] + 1e-12).all())
        self.assertTrue((x["gain"][..., 0] >= x["gain"][..., 1] - 1e-12).all())
        self.assertFalse(x["flip"][:, :, 0].any())
        self.assertFalse(x["flip"][:, 0].any())
        self.assertTrue(np.all(x["halfRetained"]))

    def test_bad_certificate(self):
        x = policy.report()[1]
        x["dual"][:, -1, 2] = 0
        with self.assertRaises(ValueError):
            check.audit(x)
        x = policy.report()[1]
        x["flip"][0, 20, 2, 0, 0, 0] = 0
        with self.assertRaises(ValueError):
            check.audit(x)
