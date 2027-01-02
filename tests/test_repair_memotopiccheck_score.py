import unittest

import numpy as np
from rtm_repair_memotopiccheck_score import probe


class TestProbe(unittest.TestCase):
    def test_access(self):
        selected = np.zeros((2, 32, 7), bool)
        selected[:, 4:12] = True
        d = {
            "site": ["south"] * 512,
            "transport": ["openapi"] * 512,
            "preferred": ["amber"] * 512,
            "mode": np.arange(512),
        }
        calls = []

        def check(transport, site, preferred, index, lane, qty):
            self.assertEqual(
                (transport, site, preferred, lane, qty),
                ("openapi", "south", "amber", "amber", 7),
            )
            calls.append(index)
            return True

        receipt = probe(d, selected, check)
        self.assertEqual(len(calls), 112)
        self.assertEqual(set(calls), set(range(292, 356, 8)))
        np.testing.assert_array_equal(receipt, np.where(selected, 1, -1))
        selected[0, 0, 0] = True
        with self.assertRaises(ValueError):
            probe(d, selected, check)
        self.assertEqual(len(calls), 112)
