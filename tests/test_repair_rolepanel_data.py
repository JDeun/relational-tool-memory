import unittest

import numpy as np
import rtm_repair_rolepanel_data as data


class NewOperations(unittest.TestCase):
    def test_panel(self):
        meta, x = data.report()
        self.assertEqual(meta["seed"], data.SEED)
        pair, side, lang, _ = data.keys()
        np.testing.assert_array_equal(pair, x["pair"])
        self.assertEqual(len(np.unique(x["inputs"])), 24)
        self.assertEqual(len(np.unique(x["outputs"])), 48)
        self.assertEqual(len({p.splitlines()[2] for p in x["route"].ravel()}), 64)
        self.assertEqual(x["coef"].shape, (2, 7, 4))
        np.testing.assert_array_equal(np.bincount(lang), [32, 32])
        np.testing.assert_array_equal(np.bincount(pair[np.arange(64), side]), 8)
        self.assertNotIn("side", x)

    def test_overlap(self):
        def row(a, b, c):
            return {
                "inputs": np.array([a]),
                "outputs": np.array([b]),
                "route": np.array(["A\nB\n" + c]),
            }

        for x in (row("a", "d", "e"), row("f", "b", "g"), row("x", "y", "c")):
            with self.assertRaises(ValueError):
                data.check(row("a", "b", "c"), x)
