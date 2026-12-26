"""Unit checks for causal intervention contrasts."""

import unittest

import numpy as np
import rtm_age_audit_contrast as r
import torch


class ContrastFeatureTests(unittest.TestCase):
    def test_single_branch(self):
        a = np.array([0.2, -0.7, 0.3, 0])
        b = np.array([-0.2, 0.3, 0.6, 0])
        x = r.features(a, b, 0.4, "withOnly")
        self.assertTrue(torch.equal(x, r.features(b, a, 0.4, "withoutOnly")))
        self.assertTrue(torch.equal(x, r.features(a, -b, 0.4, "withOnly")))
        torch.testing.assert_close(x[:, 2], x[:, 0] ** 2)
        self.assertFalse(x[-1].any())

    def test_difference(self):
        a = np.array([0.1, -0.1, 0.0, 0.4])
        b = np.array([0.1, 0.1, 0.0, -0.2])
        v = r.features(a, b, 0.3, "contrast")
        rev = r.features(b, a, 0.3, "contrast")
        self.assertFalse(v[0, 2:].any())
        self.assertTrue(v[1, 2] != 0 and v[1, 3] == 0)
        self.assertFalse(v[2].any())
        torch.testing.assert_close(rev[:, 2:], -v[:, 2:])
        torch.testing.assert_close(rev[:, :2], v[:, :2] + v[:, 2:])
        b[-1] = 0.0
        self.assertTrue(torch.equal(r.features(a, b, 0.3, "contrast")[:-1], v[:-1]))
