import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_result as s


class TestOrderResult(unittest.TestCase):
    def test_selection(self):
        x = np.full((2, 3, len(s.ARMS)), 0.12)
        x[..., 0] = 0.06
        selection = np.full((2, 3), 0.95)
        restored = np.full((2, 3), 1e-8)
        np.testing.assert_array_equal(s.gates(x, selection, restored), True)
        x[0, 0, s.ARMS.index("jointOff")] = 0.069
        restored[1, 1] = 1e-6
        selection[0, 1] = 0.94
        g = s.gates(x, selection, restored)
        self.assertFalse(g[0, 0, 5])
        self.assertFalse(g[1, 1, 5])
        self.assertFalse(g[0, 1, 5])
        self.assertTrue(g[1, 2, 5])

    def test_one_fee(self):
        world = np.array([[1, 2, 3, 1, 0, 1]])
        y = np.array([[4, 2]])
        p = np.broadcast_to(np.eye(6)[y], (1, *s.frozen.SHAPE, 2, 6))
        v = {k: p for k in ("after", "before", "restored", "corrupted")}
        v["link"] = np.broadcast_to(
            np.array([[0.0, 1.0], [1.0, 0.0]]), (1, *s.frozen.SHAPE, 2, 2)
        )
        v["action"] = np.ones((1, *s.frozen.SHAPE, 2), int)
        r = s.score(v, world, y)
        np.testing.assert_array_equal(r[..., 3], 0.06)
        np.testing.assert_array_equal(r[..., 6:], 1)
        v["action"][:] = -1
        v["after"] = np.roll(p, 1, axis=-1)
        r = s.score(v, world, y)
        np.testing.assert_array_equal(r[..., 3], 2.0)
        np.testing.assert_array_equal(r[..., 9], 0.0)

    def test_labels_strict(self):
        with self.assertRaises(ValueError):
            s.labels(np.array([["missing", "invalid"]]))
