import unittest

import numpy as np
import rtm_repair_memorecent_policy as p


class TestRecent(unittest.TestCase):
    def test_structure(self):
        h, w = p.histories()
        a = p.decide(h)
        self.assertEqual(a.shape, (256, 256, 5))
        np.testing.assert_array_equal(a[..., 2], a[..., 2].T)
        np.testing.assert_array_equal(a[..., 3], a[..., 4].T)
        np.testing.assert_array_equal(a[0, :, 1], a[-1, :, 1])
        np.testing.assert_array_equal(w.sum(1), 80**4)

    def test_change(self):
        a = p.decide(np.array([[3, 3, 3, 3], [1, 2, 1, 2]]))
        np.testing.assert_array_equal(a[0, 1, :3], [0, 0, 2])
        np.testing.assert_array_equal(a[1, 0, :3], [2, 2, 2])

    def test_bad_records(self):
        with self.assertRaises(ValueError):
            p.decide(np.ones((2, 3), int))
        with self.assertRaises(ValueError):
            p.decide(np.full((2, 4), 4))
