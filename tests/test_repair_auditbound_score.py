import unittest

import numpy as np
import rtm_repair_auditbound_score as s


class Min(unittest.TestCase):
    def test_interior(self):
        value, x = s.extreme(np.array([1, 0, 0, 1.0]))
        self.assertAlmostEqual(value, 0.25)
        self.assertAlmostEqual(x, 0.5)

    def test_edges(self):
        self.assertEqual(s.extreme(np.array([4, 3, 2, 1])), (1, 1.0))
        self.assertEqual(s.extreme(np.ones(4)), (1, 0.0))

    def test_neutral(self):
        y = s.evaluate(
            {"policy": np.full((2, 2, 20), 0.5), "law": np.full((2, 2, 4, 20), 0.05)}
        )
        np.testing.assert_allclose(y["minimum"][..., 0], 0.8)
        self.assertFalse(y["useful"].any())
        self.assertFalse(y["control"])
