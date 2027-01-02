import unittest

import numpy as np
import rtm_repair_casewrite_data as src
import rtm_repair_casewrite_tools as tools


class Panel(unittest.TestCase):
    def setUp(self):
        self.data = src.requests()
        self.data["inputs"], self.data["outputs"] = tools.library()

    def test_roles(self):
        idx = self.data["historyIndex"]
        signs = src.historic(self.data["outputs"], idx)
        np.testing.assert_array_equal(signs, 1 - 2 * idx[:, 2])
        self.assertEqual(
            len(set(self.data["history"][:, 0]) | set(self.data["prompt"][:, 0])), 128
        )

    def test_disjoint(self):
        prior = src.io.load(src.old.DEST, src.PINS[7036])
        src.examine(self.data, prior)
        for key in ("prompt", "inputs", "outputs"):
            with self.assertRaises(ValueError):
                src.examine({**self.data, key: prior[key]}, prior)
        self.data["history"] = self.data["prompt"]
        with self.assertRaises(ValueError):
            src.examine(self.data, prior)
