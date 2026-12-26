import unittest

import numpy as np
import rtm_repair_axisprobe_data as src


class NewPanel(unittest.TestCase):
    def test_disjoint(self):
        _, current = src.report()
        old = src.io.load(src.prev.DEST, src.PINS[7066])
        for key in old:
            if key not in ("index", "prompt", "example"):
                np.testing.assert_array_equal(current[key], old[key])
        self.assertFalse(np.isin(current["prompt"], old["prompt"]).any())
        self.assertFalse(np.isin(current["example"][:, 0], old["example"][:, 0]).any())
        self.assertEqual(len(np.unique(current["example"][:, 0])), 32)
        self.assertEqual(len(np.unique(current["prompt"])), 128)
