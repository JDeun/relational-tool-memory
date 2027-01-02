import unittest

import numpy as np
import rtm_repair_memoroute_data as src


class SourceTest(unittest.TestCase):
    def test_pairs(self):
        p = src.phrases()
        self.assertEqual(p.shape, (2, 4, 2, 2))
        for t, u in p.reshape(-1, 2):
            self.assertEqual(sorted(t), sorted(u))
            self.assertEqual(sum(a != b for a, b in zip(t, u, strict=True)), 2)

    def test_balance(self):
        self.assertEqual(src.ROWS.shape, (2048, 6))
        for i in (0, 1):
            sub = src.ROWS[src.ROWS[:, 4] == i]
            self.assertTrue(np.all(np.mean(sub[:, [2, 3, 5]], axis=0) == 0.5))

    def test_swapped(self):
        a, b = src.fields(("(2,)", "4", "8"), 0, 0, 1)
        self.assertIn("S = 4", a)
        self.assertEqual(b[1::2], ("8", "4"))
