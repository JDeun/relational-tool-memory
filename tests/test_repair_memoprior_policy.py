import unittest

import numpy as np
import rtm_repair_memoprior_policy as p


class PolicyTest(unittest.TestCase):
    def test_decision(self):
        self.assertEqual(p.action(0, 2, 2), 1)
        self.assertEqual(p.action(3, 2, 2), 0)
        self.assertEqual(p.action(3, 2, 1), 2)
        with self.assertRaises(ValueError):
            p.action(5, 0, 2)

    def test_observations(self):
        old = np.tile(["arg", "a", "b"], (32, 2, 1))
        ix, wrong = p.calibration(old, old)
        self.assertEqual(ix.shape, (8, 4))
        self.assertTrue((wrong == [0, 1]).all())
        with self.assertRaises(ValueError):
            p.calibration(old, old[:, :, [0, 2, 1]])
        changed = old.copy()
        changed[0, 0, 0] = "bad"
        with self.assertRaises(ValueError):
            p.calibration(old, changed)

    def test_no_world(self):
        d = {"testPhi": np.zeros((32, 3, 2, 6))}
        z = {"paths": np.zeros((2, 32, 2, 2, 2, 2, 2, 16), int)}
        choices = p.paths(d, z)
        self.assertEqual(choices.shape, (3, 32, 2, 2, 2, 2, 2, 2, 2, 3))
        z["paths"][..., 0, 0] = 1
        with self.assertRaises(ValueError):
            p.paths(d, z)
