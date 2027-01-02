"""Exact toy price envelopes for BERYL."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_beryl as b


class TestBeryl(unittest.TestCase):
    def test_parallel(self):
        x = b.Line("a", 1, 0)
        self.assertIsNone(b.region(x, [b.Line("b", 2, 0)]))

    def test_three_way(self):
        lines = [
            b.Line("none", 0, 0),
            b.Line("post", Q(1, 4), Q(1, 2)),
            b.Line("pre", Q(1, 2), 1),
        ]
        result = b.envelope(lines)
        self.assertEqual(result["max_c"], "1/2")
        self.assertEqual(result["points"][1]["isolated"], ["post"])
        self.assertEqual(result["points"][1]["choice"], "none")
        self.assertEqual([r["choice"] for r in result["intervals"]], ["pre", "none"])

    def test_free_tie(self):
        result = b.envelope([b.Line("none", 0, 0), b.Line("pre", 0, 1)])
        self.assertIsNone(result["max_c"])
        self.assertEqual(result["points"][0]["isolated"], ["pre"])

    def test_middle(self):
        lines = [
            b.Line("none", 0, 0),
            b.Line("post", Q(3, 8), Q(1, 2)),
            b.Line("pre", Q(1, 2), 1),
        ]
        self.assertEqual(b.region(lines[1], lines), (Q(1, 4), Q(3, 4)))

    def test_paths(self):
        laws = [[(2, 2), (1, 1), (1, 1), (1, 1), (1, 1)]] * 2
        for m, n in ((Q(0), 18), (Q(1, 4), 36)):
            paths = dict(b.enumerate_paths(laws, 0, b.j.marks(Q(1, 16), m)))
            self.assertEqual(len(paths), n)
            self.assertEqual(paths["post:8:01"][0].index, 3)
            self.assertEqual(paths["post:8:01"][0].when, "none")
