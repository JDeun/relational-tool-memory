import unittest

import numpy as np
import rtm_repair_tagbank_data as src
from rtm_repair_tagbank_tools import bank, execute


class Panel(unittest.TestCase):
    def test_position(self):
        d = src.panel(bank())
        g, lng, y = d["index"].T
        np.testing.assert_array_equal(np.bincount(4 * g + 2 * lng + y), [4] * 32)
        np.testing.assert_array_equal(
            np.sort(d["order"], axis=-1), 4 * (2 * g + lng)[:, None] + np.arange(4)
        )
        self.assertEqual(len(set(d["example"][:, 0])), 128)
        self.assertEqual(len(set(d["historyExample"][:, 0])), 32)
        for (i, _, s), (x, out), q in zip(
            d["index"], d["example"], d["query"], strict=True
        ):
            self.assertEqual(execute(i, s, x), out)
            self.assertEqual(q.split("`")[1::2], [x, out])

    def test_disjoint(self):
        _, d = src.report()
        self.assertFalse(set(d["example"][:, 0]) & set(d["historyExample"][:, 0]))
        self.assertEqual(d["general"].shape, (24,))

    def test_repeat(self):
        x = bank()
        x[0, 4] = x[0, 1]
        with self.assertRaises(ValueError):
            src.panel(x)
