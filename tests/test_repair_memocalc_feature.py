import unittest

import numpy as np
import rtm_repair_memocalc_feature as f


class Arithmetic(unittest.TestCase):
    def test_ops(self):
        self.assertEqual(f.ops(11, 3), (14, 8, 33, 8, 3, 4, 2, 3, 11))
        self.assertEqual(f.ops(0, 0)[4:7], (None, None, None))
        self.assertIn((0, 1, 4), f.matches((13, 5), 2)[1])
        self.assertIn((0, 1, 2, 2, 1), f.matches((2, 5, 3), 7)[2])

    def test_intersection(self):
        x = f.observe("(4, 4)", "8")
        y = f.observe("(3, 7)", "10")
        c = [f.observe("(7, 8)", s) for s in ("15", "56")]
        a, b = f.evidence([x], c)
        u, v = f.evidence([x, y], c)
        self.assertTrue(np.all(v <= b))
        self.assertGreater(u[10], 0)
        self.assertEqual(len(a), 19)
        self.assertEqual(v[2].sum(), 0)

    def test_swap(self):
        r = [("(3, 5)", "15")]
        q = ("(4, 9)", "13", "36")
        x = f.pack([f.materialize(r, q, s) for s in [0, 1]])
        self.assertIn("A: 13", x[0][0])
        np.testing.assert_array_equal(x[2][0, 0], [0, 1])
        with self.assertRaises(ValueError):
            f.materialize(r, (q[0], "1", "1"), 0)

    def test_condition(self):
        a = np.asarray([["h", "1", "2"], ["p", "3", "4"], ["q", "5", "6"]])
        rows = f.histories(a, 0)
        self.assertEqual(rows[3], (("h", "2"), ("p", "3")))
        self.assertEqual(rows[2], (("h", "1"), ("p", "3")))
