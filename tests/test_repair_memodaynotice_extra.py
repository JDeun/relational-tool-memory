import unittest

import numpy as np
import rtm_repair_memodaynotice_data as data
from rtm_repair_memodaynotice_extra import route


class Materials(unittest.TestCase):
    def test_balanced(self):
        _, obs = data.report()
        self.assertTrue({"source", "truth", "target"}.isdisjoint(obs))
        self.assertEqual(obs["reports"].shape, (64, 4, 2))
        self.assertEqual(len(set(obs["questions"])), 64)
        self.assertEqual(len(set(obs["reports"].flat)), 256)
        np.testing.assert_array_equal(obs["display"].sum(1), 2)
        for row in obs["reports"]:
            self.assertEqual(len(set(map(tuple, row))), 4)
            for texts in row.T:
                self.assertEqual(len(set(texts)), 2)
        for row in data.layout()[0]:
            np.testing.assert_array_equal(np.sort(row @ [2, 1]), np.arange(4))

    def test_recheck_overrides(self):
        h = np.tile([2, 3, 2], (64, 2, 1))
        calls = np.tile([1] * 3 + [0] * 5, 8)
        probe = np.where(calls[:, None], [4, 5, 5], -1)
        np.testing.assert_array_equal(route(h, calls, probe), calls)
        probe[0, 2] = 7
        with self.assertRaises(ValueError):
            route(h, calls, probe)
