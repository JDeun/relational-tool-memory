import unittest
from fractions import Fraction
from math import comb

import numpy as np
import rtm_repair_uncertain_policy as policy
import rtm_repair_uncertain_verify as check
from rtm_repair_losslimit_policy import solve
from rtm_repair_losslimit_verify import changes


class UncertainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = []
        for q in (np.array([0.9, 0.75]), np.array([0.8, 0.625])):
            rule = policy.design(q, solve(q, 20, 0.01)[0])
            cls.panels.append((q, rule, check.panel(rule["flip"], q)))

    def test_interior_against_sign_enumeration(self):
        # Work in accuracy space here. Each panel has its own weak interval.
        for (q, rules, result), limits in zip(
            self.panels, ((0.70, 0.80), (0.575, 0.675)), strict=True
        ):
            for t in (0.13, 0.5, 0.87):
                weights = [comb(21, k) * t**k * (1 - t) ** (21 - k) for k in range(22)]
                weak = (1 - t) * limits[0] + t * limits[1]
                table = changes(np.array([q[0] - 0.05, weak]), 20)
                actual = np.einsum("mko,rko->mr", rules["flip"], table[..., 1])
                value = result["coefficient"] @ weights
                for direction in (0, 2):
                    np.testing.assert_allclose(
                        value, actual[:, direction], atol=1e-13, rtol=0
                    )
                self.assertTrue(np.all(value >= result["lower"] - 1e-13))

    def test_subdivision_at_interior_minimum(self):
        # (t - 1/2)**2 has a negative middle coefficient but minimum zero.
        quarter = Fraction(1, 4)
        self.assertEqual(check.lower_bound([quarter, -quarter, quarter]), 0)

    def test_history_ceiling(self):
        for index, (_, rules, result) in enumerate(self.panels):
            np.testing.assert_allclose(
                result["dual"][0], rules["corner"], atol=1e-13, rtol=0
            )
            np.testing.assert_array_equal(result["optimal"], [True, index == 0])
            self.assertEqual(int(rules["pick"]), 1 - index)
            self.assertGreater(result["lower"][-1], 0)
            self.assertGreater(result["dual"][1, 0], result["dual"][0, 0])
            self.assertAlmostEqual(result["dual"][1, 1], result["dual"][0, 1])
        self.assertGreater(self.panels[1][2]["gap"][1], 1e-5)

    def test_loss_cap(self):
        for index, (q, rules, result) in enumerate(self.panels):
            losses = result["worstLoss"]
            self.assertTrue(result["originalFails"])
            self.assertAlmostEqual(losses[0], (0.012, 0.014)[index])
            self.assertEqual(bool(losses[2] > 0.01), index == 1)
            np.testing.assert_allclose(losses[[1, 3]], 0.01, atol=1e-13, rtol=0)
            # Keep the gain below its ceiling but exceed the independent loss cap.
            x = rules["flip"].copy()
            x[-1] = x[1] * 1.001
            with self.assertRaisesRegex(ValueError, "Inconsistent bounds"):
                check.panel(x, q)

    def test_invalid_rule(self):
        _, rules, _ = self.panels[0]
        for rows in ([0], [0, 20]):
            # Dropping both extreme counts preserves symmetry but breaks monotonicity.
            x = rules["flip"][-1].copy()
            x[rows] = 0
            with self.assertRaises(ValueError):
                check.extract(x)
        with self.assertRaises(ValueError):
            policy.design(np.array([0.8, 0.72]), rules["flip"][:2])
