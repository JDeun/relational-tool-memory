"""TANDEM decision checks. Only hand-written probabilities and tiny input rows."""

import unittest
from fractions import Fraction as Q
from unittest.mock import patch

try:
    import numpy as np
    import torch  # noqa: F401
except ModuleNotFoundError:
    policy = None
else:
    import rtm_repair_memodaydory_tandem_policy as policy


@unittest.skipIf(policy is None, "requires numpy and torch")
class TandemDecisions(unittest.TestCase):
    def test_conditional_second_signal(self):
        # First zero proves D=0. First one leaves either disturbance possible.
        sensor = policy._sensor([[0, 0, 0], [0, 1, 0], [1, 1, 1]])
        law = policy._law(Q(0), Q(1, 2), Q(0), sensor)
        self.assertEqual(policy._table((law,)), (1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1))
        self.assertEqual(len(set(policy._TREES)), 38)
        for tree in policy._TREES:
            bits, calls = policy._action(tree)
            if not calls[0]:
                self.assertEqual(len(set(bits)), 1)
            for j in (0, 2):
                if calls[j] < 2:
                    self.assertEqual(bits[j], bits[j + 1])

    def test_perfect_copy_and_cost_tie(self):
        sensor = policy._sensor([[0, 0, 0], [1, 1, 1]])
        for d, ask in ((Q(1, 64), 0), (Q(1, 32), 1)):
            law = policy._law(Q(0), d, Q(0), sensor)
            plan = policy._table((law,))
            self.assertEqual(plan[:3], (ask, 0, 0))
            self.assertEqual(plan[9:], (0, 0, ask, ask))

    def test_dependence_and_robust_endpoints(self):
        sensor = policy._sensor([[0, 0, 0], [1, 1, 1]])
        plans = policy._alternatives(Q(1, 2), (Q(1), Q(0)), sensor)
        # E=1-D makes a blind inversion optimal. Independence removes the
        # evidence, whereas robust selection hedges with one observation.
        self.assertEqual(plans["joint"][:3], (0, 0, 0))
        self.assertEqual(plans["joint"][9:], (1, 1, 1, 1))
        self.assertEqual(plans["independent"][9:], (0, 0, 0, 0))
        self.assertEqual(plans["robust"][:3], (1, 0, 0))
        self.assertEqual(plans["robust"][9:], (0, 0, 1, 1))
        with self.assertRaises(ValueError):
            policy._law(Q(1, 8), Q(1, 4), Q(1, 2), sensor)
        with self.assertRaises(ValueError):
            policy._sensor([[0, 0, 0]])

    def test_role_sign_and_fractional_laplace(self):
        estimates = np.array([[[1, 1], [0, 1]], [[0, 0], [1, 0]]])
        training = {
            "forced": [[0, 1], [1, 1]],
            "drift": [[0, 1], [0, 1]],
            "observed": [[1, 0], [1, 1]],
        }
        prior = Q(3, 8)
        rates = np.full((2, 2), prior, dtype=object)
        scores = np.array([[0.125, -0.25], [0.75, 0.875]])
        thresholds, errors = policy._fit(training, estimates, rates, scores)
        self.assertEqual(thresholds[prior], 0.5)
        self.assertEqual(errors[prior, 0], (Q(3, 5), Q(3, 5)))
        self.assertEqual(errors[prior, 1], (Q(2, 5), Q(2, 5)))
        with self.assertRaises(ValueError):
            policy._fit(
                {**training, "observed": [[0, 1], [1, 1]]}, estimates, rates, scores
            )

    def test_request_locality(self):
        # Stub the already reconstructed histories, not the decision algorithm.
        tiny = {"tools": [0, 0], "cal": [[[0, 0, 0], [1, 1, 1]]]}
        mem = np.zeros((2, 2, 15), dtype=np.int64)
        mem[:, 1, 0] = 1
        rates = np.full((2, 2), Q(1, 16), dtype=object)
        training = {"forced": [[0, 0], [1, 1]], "drift": [[0, 1], [0, 1]]}
        scores = np.array([[0.125, 0.25], [0.75, 0.875]])
        changed = scores.copy()
        changed[0, 1] = 0.5
        with (
            patch.object(policy, "memory", return_value=mem),
            patch.object(policy, "_rates", return_value=rates),
        ):
            original = policy.policies(training, tiny, tiny, scores, scores)
            updated = policy.policies(training, tiny, tiny, scores, changed)
        self.assertEqual(set(original), {"joint", "independent", "robust", "driftOnly"})
        for key, x in original.items():
            self.assertEqual(x.shape, (2, 2, 13))
            self.assertEqual(x.dtype, np.int64)
            self.assertTrue(np.isin(x, (0, 1)).all())
            np.testing.assert_array_equal(x[1], updated[key][1])
            np.testing.assert_array_equal(x[0, 0], updated[key][0, 0])
        np.testing.assert_array_equal(original["driftOnly"], mem[..., 2:])
        self.assertFalse(
            np.array_equal(original["joint"][0, 1], updated["joint"][0, 1])
        )
