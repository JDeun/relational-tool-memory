import unittest

import numpy as np
import rtm_repair_write_verify as v


class WriteAudit(unittest.TestCase):
    def test_plan_shapes(self):
        w = np.arange(13) / 12
        outputs = np.zeros((2, 2, 5, 13))
        ends = np.tile([-3.0, 0.1, 2.0], (2, 2, 5, 1))
        p = v.actions.strategies(outputs, ends, w)
        self.assertEqual(p.shape, (2, 2, 5, 5, 13))
        action = v.actions.decide(p)
        self.assertTrue((action[:, :, 0] == 2).all())
        np.testing.assert_array_equal(action[0, 0, 1, 0], [0] * 6 + [2] + [1] * 6)
        self.assertTrue((action[:, :, 2] == 1).all())
        self.assertTrue((action[:, :, 3] == 2).all())
        np.testing.assert_equal(p[0, 0, 4, 0, 0], p[0, 0, 1, 0, 0])
        np.testing.assert_equal(p[0, 0, 4, 0, -1], p[0, 0, 1, 0, -1])

    def test_floor(self):
        # An uninformative prefix leaves the target fully ambiguous.
        weight = np.array([[[0.9, 0.1], [0, 0]]])
        self.assertAlmostEqual(v.limit(weight, 0.5), 0.14)
        self.assertAlmostEqual(v.limit(weight, 1.0), 12 * 0.14 / 64)
        # Perfect orientation is insufficient for random reports.
        self.assertAlmostEqual(
            v.limit(np.array([[[0.45, 0.05], [0.45, 0.05]]]), 1.0), 0.14
        )

    def test_gate_orientation(self):
        primary = np.zeros((2, 2, 2, 2, 11, 3))
        primary[..., 2, 2] = 0.4
        primary[1, 1, 0, 1, 0, 2] = 0.131
        primary[..., 5, 2] = 0.1
        x = {"primary": primary, "common": primary, "avg": primary.mean(1)}
        c = {
            "controls": np.ones((2, 2, 2, 4), bool),
            "sensitivity": np.ones((2, 2, 2, 5)),
        }
        z = v.detail.gates(x, c, np.zeros((2, 2, 2)))
        self.assertEqual(z["passed"].sum(), 7)
        self.assertFalse(z["passed"][1, 0, 1])
        self.assertFalse(z["distinct"].any())

    def test_prefix_cost(self):
        suffix = np.zeros((2, 2, 11, 13, 2))
        y = v.score.block(suffix, np.ones((2, 2, 13)) / 13, np.array([0.1, 1.0]))
        np.testing.assert_allclose(y[..., 2], 12 * 0.14 / 64)
