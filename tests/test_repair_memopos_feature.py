import unittest

import numpy as np
import rtm_repair_memopos_feature as f


class PositionTest(unittest.TestCase):
    def test_reorder(self):
        a = f.location("('east-west',)", "'west east'")
        b = f.location("('east-west',)", "'east west'")
        self.assertFalse(np.array_equal(a, b))
        self.assertEqual(a.shape, (f.WIDTH,))
        c = f.alignment(("u", "v"), ("v", "u")).reshape(8, 8)
        self.assertGreater(c[2, 6], 0)
        self.assertGreater(c[6, 2], 0)
        self.assertEqual(c[2, 2], 0)
        np.testing.assert_allclose(np.linalg.norm(c), 1)

    def test_relative(self):
        a = f.location("('xqxq','q')", "1")
        b = f.location("('xqxq','q')", "3")
        self.assertLess(a @ b, 1)
        self.assertEqual(f.location("(3,)", "4")[0], 1.0)
        self.assertEqual(f.location("([],)", "0")[0], 1.0)
        self.assertEqual(f.location("('aba',)", "99")[0], 1.0)
        self.assertEqual(f.location("('b',)", "'z'")[0], 1.0)
        with self.assertRaises(TypeError):
            f.location("2", "1")

    def test_symmetry_and_norm(self):
        x = "([1,3,1],1)"
        a = f.paired(x, "0")
        b = f.paired(x, "2")
        self.assertAlmostEqual(
            a[1] @ b[1],
            0.75 * (a[0] @ b[0]) + 0.25 * (f.location(x, "0") @ f.location(x, "2")),
        )
        p = np.array([[[x, "0", "2"]] * 3])
        old, new = f.encode(p)
        self.assertEqual(new.shape[-1] - old.shape[-1], f.WIDTH)
