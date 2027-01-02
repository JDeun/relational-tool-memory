import unittest

import numpy as np
import rtm_repair_memofit_data as d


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

    def test_ordinary(self):
        from rtm_repair_memofit_ordinary import items

        x = items()
        self.assertEqual(x["unrelated"].shape, (48,))
        self.assertTrue((x["paired"][:, 1] != x["paired"][:, 2]).all())
        for j in (0, 24):
            self.assertEqual(len(set(x["unrelated"][j : j + 24])), 24)
