import unittest

import numpy as np
import rtm_repair_rulefactor_policy as p


class Factor(unittest.TestCase):
    def test_partition(self):
        h = np.array([[1, 1], [1, 1], [-1, -1], [-1, -1]])
        x = np.array([[8, 9], [4, 3], [9, 8], [3, 4]])
        a = p.decompose(h, x, np.array([8, 9]))
        np.testing.assert_array_equal(a[1], [1, 0, 1, 0])
        np.testing.assert_array_equal(a[2], [2, 2, 0.5, 0.5])
        np.testing.assert_array_equal(a[3], [4, 0, 1, 0])
        match = np.array([[[True, False], [False, True], [False, True], [True, False]]])
        out, s = p.scores(h, h, a, match)
        self.assertTrue(s[0])
        self.assertEqual(out[0, 0, 2], 0)
        self.assertGreater(out[0, 0, 3], 0)

    def test_restore_only_when_missing(self):
        h = np.array([[1, 1], [-1, -1]])
        c = np.array([[1, 1], [1, 1], [1, 7], [1, 7]])
        match = np.array([[[1, 0], [0, 1]]])
        out, s = p.scores(h, h, c, match)
        self.assertTrue(s[0])
        self.assertEqual(out[0, 0, 4], 0)
        c[3] = 0
        out, s = p.scores(h, h, c, match)
        self.assertFalse(s[0])
        self.assertEqual(out[0, 0, 4], 0.75)

    def test_information(self):
        d = p.inputs()
        d["index"][:, 2] = -1
        d.pop("score")
        f = p.policy(d)
        self.assertEqual(f["score"].shape, (4, 4, 2, 128, 5))
        np.testing.assert_array_equal(
            f["score"][:, :, 0, :, :2], f["score"][:, :, 1, :, :2]
        )
