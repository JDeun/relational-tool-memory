import unittest
from itertools import product

import rtm_repair_memodaydory_lupin as lupin


class LupinTests(unittest.TestCase):
    def test_encoding(self):
        self.assertEqual(
            [lupin.encode(*p) for p in product((-1, 1), repeat=2)], list("0123")
        )

    def test_retained_opposite_source(self):
        row = lupin.event(1, -1, True, -1, (-1, 1), (-1, 1))
        self.assertEqual(
            row,
            {
                "observed": "2",
                "device": "3",
                "source": "2",
                "mask": "1",
                "selector": "1",
                "retain_fresh": "2",
            },
        )

    def test_redraw_same_source(self):
        row = lupin.event(-1, 1, False, 1, (-1, -1), (1, 1))
        self.assertEqual(row["observed"], "2")
        self.assertEqual(row["device"], "1")
        self.assertEqual(row["source"], "1")
        self.assertEqual(row["retain_fresh"], "1")

    def test_selector_mean(self):
        cases = [
            lupin.event(1, 1, False, -1, (-1, 1), p)["observed"]
            for p in product((-1, 1), repeat=2)
        ]
        self.assertEqual(sorted(cases), list("0123"))
