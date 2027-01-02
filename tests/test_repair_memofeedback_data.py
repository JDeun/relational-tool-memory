import unittest

import numpy as np
import rtm_repair_memofeedback_data as d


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
