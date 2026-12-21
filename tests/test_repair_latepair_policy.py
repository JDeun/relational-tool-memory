import unittest

import numpy as np
import rtm_repair_latepair_policy as p


class Late(unittest.TestCase):
    def test_direct(self):
        self.assertEqual(
            (len(p.METHODS), len(p.READERS), len(set(p.DIRECT))), (118, 68, 60)
        )
        d = np.full((4, 128), 0.25)
        v = p.direct(np.zeros(128), d, -np.ones_like(d))
        self.assertEqual(v.shape, (4, 19, 128))
        np.testing.assert_array_equal(v[0, :, 0], [-1] * 10 + [1, 1, -1, -1] + [-1] * 5)
        with self.assertRaises(ValueError):
            p.direct(np.zeros(128), d, 5 * d)

    def test_restore(self):
        x = np.zeros((44, 128, 2, 2))
        group = np.arange(128) // 16
        x[29, :, 0, 0] = 1
        x[42, group == 2, 0, 0] = 1
        np.testing.assert_array_equal(p.restoration(x, group), [0, 0])
        x[40, 0, 0, 1] = 0.1
        np.testing.assert_array_equal(p.restoration(x, group), [0.1, 1])
        with self.assertRaises(ValueError):
            p.restoration(x[:-1], group)
