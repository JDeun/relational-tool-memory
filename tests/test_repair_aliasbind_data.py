import unittest

import numpy as np
import rtm_repair_aliasbind_data as src
import rtm_repair_aliasbind_tools as tools


class AliasPanel(unittest.TestCase):
    def test_orders(self):
        idx, text = src.questions()
        self.assertEqual(text.shape, (64, 2))
        self.assertEqual(len(set(map(tuple, idx))), 64)
        for x, y in text:
            a, b = x.splitlines(), y.splitlines()
            self.assertEqual(a[0][3:], b[1][3:])
            self.assertEqual(a[1][3:], b[0][3:])
            self.assertEqual(a[2:], b[2:])

    def test_intervention(self):
        _, out = tools.library()
        rows = src.traces(out)
        self.assertEqual(rows[:, :, 0].sum(), 0)
        np.testing.assert_array_equal(rows[:, :, 2], rows[:, :, 3])
        out[2, 1, 0, 3] = out[2, 0, 0, 3]
        with self.assertRaises(ValueError):
            src.traces(out)

    def test_unseen_output(self):
        with self.assertRaises(ValueError):
            src.infer(["a", "b"], "c")
        self.assertEqual(src.infer(["a", "a"], "a"), 0)
