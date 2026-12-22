import unittest

import numpy as np
import rtm_repair_memoprobe_data as d


class PanelTest(unittest.TestCase):
    def test_balance(self):
        x = d.sources()
        self.assertEqual(x["aliases"].shape, (32, 2))
        self.assertEqual(len(set(x["instructions"].flat)), 128)
        for i, l in np.ndindex(32, 2):
            a, b = x["instructions"][i, l]
            self.assertEqual(sorted(a), sorted(b))
            self.assertNotEqual(a, b)
            self.assertEqual(
                sorted("".join(x["headers"][i, l, 0])),
                sorted("".join(x["headers"][i, l, 1])),
            )

    def test_family(self):
        x = d.old.prior.prior.prior.prior.panel(
            d.materialize(), np.array(["stub"] * 24)
        )
        d.independent(x, [])
        with self.assertRaises(ValueError):
            d.independent(x, [x])
        for group in np.asarray(x["runs"]).reshape(8, 4, 3, 3):
            for k in (0, 1):
                _vals, counts = np.unique(group[:, k, 1:], return_counts=True)
                self.assertTrue(counts.max() >= 2 and counts.max() <= 4)
        for j in range(0, 32, 4):
            self.assertEqual(len(set(d.sources()["styles"][j : j + 4])), 4)
            signatures = set()
            for _, functions, *cases in d.factories()[j : j + 4]:
                for func in functions:
                    for args in cases:
                        signatures.add((tuple(map(type, args)), type(func(*args))))
            self.assertEqual(len(signatures), 1)
