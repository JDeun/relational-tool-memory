"""Check the fault-information criterion and the fallback in low-value streams."""

import unittest

import numpy as np
import rtm_age_fault_choice as policy


class TimingTests(unittest.TestCase):
    def test_disagreement_and_uncertainty(self):
        rows = np.array(
            [
                [0.0, 0.0, 1, 0],
                [0.25, 0.25, 0.5, 0.5],
                [0.0, 0.5, 0.5, 0.5],
                [0.0, 1.0, 0.0, 1],
            ]
        )
        info = policy.choose(rows)
        self.assertEqual(info["value"], [0, 0, 0.25, 0])
        self.assertEqual(info["sensitive"], 2)
        self.assertEqual(info["uncertain"], 1)
        rows[3] = [1, 0, 1, 0]
        self.assertEqual(policy.choose(rows), info)

    def test_fallback_and_symmetry(self):
        stuck = np.array([[0.1, 0, 1, 0]] * 4)
        self.assertEqual(policy.choose(stuck)["sensitive"], 3)
        self.assertEqual(policy.choose(stuck)["uncertain"], 3)
        rng = np.random.default_rng(109801)
        for _ in range(20):
            joint = rng.dirichlet(np.ones(4), size=4).reshape(4, 2, 2)
            z = np.column_stack((joint[:, :, 1], joint.sum(-1)))
            self.assertEqual(policy.choose(z), policy.choose(z[:, [1, 0, 3, 2]]))
