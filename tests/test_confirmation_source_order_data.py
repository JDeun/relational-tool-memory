import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_data as s


class TestOrderData(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(s.CATALOG.shape, (36, 2, 3))
        self.assertEqual(len(set(map(tuple, s.CODES))), 6)
        self.assertEqual(len(set(map(tuple, s.CATALOG.reshape(36, 6)))), 36)

    def test_observed(self):
        source = "|".join(s.native.parts("D"))
        a, b, c = [s.native.apply(t, source) for t in s.native.ORDERS[:3]]
        log = [(a, b, c, c), (a, b, c, b), (b, a, c, c)]
        data = s.examples(log, "D")
        np.testing.assert_array_equal(data["changed"], [True, False, True])
        self.assertEqual(data["counts"][1], 2)
        self.assertEqual(data["hits"][1], 1)
        with self.assertRaises(ValueError):
            s.examples([(a, b, a, c)], "D")

    def test_invalid_cycle(self):
        cycle = next(v for v in np.ndindex(2, 2, 2) if v not in map(tuple, s.CODES))
        text = "|".join(s.native.options("Z")[i][b] for i, b in enumerate(cycle))
        with self.assertRaises(ValueError):
            s.decode("Z", text)
