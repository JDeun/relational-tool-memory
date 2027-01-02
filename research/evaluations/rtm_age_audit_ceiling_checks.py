"""Check routing ceilings by enumerating all choices on a small grid."""

import itertools
import unittest

import numpy as np
import rtm_age_audit_ceiling as c


class RoutingTests(unittest.TestCase):
    def test_enumeration(self):
        p = np.array(
            [
                [[0.5, 0.25], [0.75, 0.5]],
                [[0.25, 0.5], [0.5, 0.75]],
                [[1.0, 0.75], [0.0, 0.25]],
            ]
        )
        y = np.array([[1, 0], [0, 1]])
        mask = np.array([[False, True], [True, True]])
        bounds = c.ceilings(y, p, mask)

        def best(target, per_step, post):
            values = []
            for route in itertools.product(range(len(p)), repeat=4 if per_step else 2):
                ids = np.reshape(route, (2, -1))
                pick = p[(ids,) + tuple(np.indices(y.shape))]
                if post:
                    pick = np.where(mask, pick, p[0])
                values.append(np.mean((p[0] - target) ** 2 - (pick - target) ** 2))
            return max(values)

        for k, step, post in (
            ("history", False, False),
            ("postHistory", False, True),
            ("site", True, False),
            ("postSite", True, True),
        ):
            self.assertEqual(bounds[k]["gain"], best(y, step, post))
        peak = max(
            best(np.reshape(t, y.shape), True, False)
            for t in itertools.product([0, 1], repeat=4)
        )
        self.assertEqual(bounds["anyBinaryTargets"]["gain"], peak)

    def test_threshold(self):
        self.assertFalse(c.ratio(1, 2000)["below"])
        self.assertTrue(c.ratio(1, 2001)["below"])
        with self.assertRaises(AssertionError):
            c.ceilings(np.array([[0.4]]), np.ones((2, 1, 1)), np.ones((1, 1), bool))
