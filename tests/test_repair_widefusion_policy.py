import unittest

import numpy as np
import rtm_repair_widefusion_policy as p


class Readout(unittest.TestCase):
    def test_signs(self):
        slots = np.arange(128) // 8
        order = 4 * slots[:, None] + np.arange(4)
        h = np.broadcast_to(np.eye(2)[[0, 0, 1, 1, 0]], (128, 2, 5, 2)).copy()
        y = np.tile([1, 1, -1, -1], (4, 16))
        u = np.full((4, 128), 0.25)
        e = p.retrieve(h, order, np.arange(64) % 2, y, u)
        np.testing.assert_allclose(e, 0.75)
        np.testing.assert_allclose(
            p.retrieve(h, order, np.arange(64) % 2, -y, u), -0.75
        )
        h[:, 1, 4] = [0, 1]
        np.testing.assert_allclose(p.retrieve(h, order, np.arange(64) % 2, y, u), 0.0)
        h[:, 0, 4] = 0
        with self.assertRaisesRegex(ValueError, "marker"):
            p.retrieve(h, order, np.arange(64) % 2, y, u)

    def test_control_ids(self):
        u = np.full((4, 128), 0.25)
        e = np.full_like(u, -0.5)
        out = p.combine(np.ones(128), u, e, -u)
        self.assertEqual(out.shape, (4, 19, 128))
        np.testing.assert_array_equal(
            out[0, :, 0],
            [-1, -1, 1, -1, -1, -1, 1, 0, -1, -1, 1, 0, -1, -1, -1, 1, 0, -1, -1],
        )
        self.assertEqual(len(p.DIRECT), 41)
        self.assertEqual(len(set(p.READERS)), 44)
