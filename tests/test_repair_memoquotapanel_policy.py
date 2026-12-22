import unittest

import numpy as np
import rtm_repair_memoquotapanel_policy as p


class Matrix(unittest.TestCase):
    def test_axes(self):
        q = p.timing.base
        d = p.io.load(q.DEST, p.PINS[8062])
        y = p.io.load(q.file(8065, "policy"), p.PINS[8065])
        y["pred"] = np.tile(y["pred"], (3, 2, 1, 1, 1, 1))
        a = np.zeros((2, 3, 5), int)
        a[:, 1, 0] = 1
        public = np.ones((2, 4, 8, 6), int)
        public[:, :, 4:, 0] = 0
        data = p.decisions(d, y, public, a)
        self.assertEqual(data["actions"].shape, (3, 2, 2, 2, 4, 8, 4, 2))
        self.assertEqual(data["off"].shape, (2, 2, 4, 8, 2))
        np.testing.assert_array_equal(
            data["actions"][..., -1, :, 0, :], data["actions"][..., -1, :, 1, :]
        )
        y["pred"][2, 1, 0, 0, 1, 1] += 1
        with self.assertRaises(AssertionError):
            p.disabled(d, y, public)
