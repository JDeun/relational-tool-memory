import unittest

import numpy as np
import rtm_repair_memoconfirm_policy as p


class TestConflict(unittest.TestCase):
    def test_order(self):
        z = p.decisions()
        a = z["checkLeft"]
        self.assertEqual(a[4, 7, 1, 1], 1)
        self.assertEqual(a[8, 3, 1, 1], 0)
        self.assertEqual(a[0, 8, 1, 1], 0.5)
        np.testing.assert_array_equal(a[:, :, 1, 0], 1.0)
        np.testing.assert_array_equal(a[:, :, 0, 0], 0.5)
        np.testing.assert_array_equal(a + np.transpose(a, (1, 0, 3, 2)), 1.0)
        np.testing.assert_array_equal(z["repeatChoice"], [0] * 4 + [0.5] + [1] * 4)

    def test_mirror(self):
        h = p.history()
        np.testing.assert_array_equal(h[0], h[1, ::-1])
        self.assertEqual(h[0, 8], 31**4)
        self.assertEqual(h[0, 0], 8**4)

    def test_no_query(self):
        def add(x):
            if x < 0:
                raise AssertionError("Attempted a query")
            return x + 1

        items = [
            ("a", (add, lambda x: x + 2), (k,), (-1,), (k + 1,), (-2,))
            for k in range(64)
        ]
        d = {"runs": np.stack([p.execute(items)] * 2, 2)}
        a = p.observations(d, items)
        self.assertEqual(a.shape, (2, 4, 64, 2, 3))
        np.testing.assert_array_equal(a[:, 1, ..., 0], a[:, 1, ..., 2])
        np.testing.assert_array_equal(a[:, 2, ..., 1], a[:, 2, ..., 2])
        d["runs"][0, 0, 0, 1] = "oops"
        with self.assertRaises(ValueError):
            p.observations(d, items)
