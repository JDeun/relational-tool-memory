"""Non-target constraints and reply-integrated value tests for R1631."""

import unittest

import numpy as np
import rtm_carry_alternative as study


class AlternativeChecks(unittest.TestCase):
    def test_separating_witness(self):
        mass = np.zeros((3, 16))
        mass[0, 0] = mass[1, 5] = 0.5
        replies, v, actions = study.options(mass, 1)
        self.assertEqual(replies.shape, (3, 2, 3, 2))
        expected = 1 + 0.99 * np.log2(0.99) + 0.01 * np.log2(0.01)
        self.assertAlmostEqual(v[1, 0], expected)
        self.assertAlmostEqual(v[1, 2], 0.49**2)
        np.testing.assert_array_equal(actions[4], [0.0, 1.0, 0.0])
        with self.assertRaises(AssertionError):
            study.options(mass, 0)

    def test_uninformative_and_fault_only(self):
        mass = np.zeros((3, 16))
        mass[0, 0] = mass[1, 1] = mass[2, 2] = 1 / 3
        _, v, actions = study.options(mass, 1)
        np.testing.assert_allclose(v[:, 0], 0, atol=1e-12, rtol=0)
        self.assertGreater(v[0, 1], 0.5)
        np.testing.assert_allclose(actions[4], np.full(3, 1 / 3))
        np.testing.assert_allclose(actions[5], [1.0, 0.0, 0.0])

    def test_direct_risk_enumeration(self):
        rng = np.random.default_rng(163101)
        for point in study.POINTS:
            joint = rng.uniform(size=(3, 16))
            joint[:2, ((study.MASK >> point) & 1) == 1] = 0
            joint /= joint.sum()
            replies, values, actions = study.options(joint, point)
            y = joint[:, 1::2].sum()
            for j, r in enumerate(replies):
                np.testing.assert_allclose(r.sum(0), joint.reshape(3, 8, 2).sum(1))
                risk = 0.0
                for response in r:
                    p = response[:, 1].sum() / response.sum()
                    risk += (
                        response[:, 1].sum() * (1 - p) ** 2
                        + response[:, 0].sum() * p**2
                    )
                self.assertAlmostEqual(y * (1 - y) - risk, values[j, 2])
            np.testing.assert_allclose(actions.sum(-1), 1.0)
