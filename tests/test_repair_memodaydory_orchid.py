import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_orchid as o


def threshold(n):
    # Only role matters. Same action in every cell, but one answer can change.
    return [[[1, [int(i > 0), 1]] for _ in range(n + 1)] for i in range(n + 1)]


class TestOrchid(unittest.TestCase):
    def test_prefix_likelihood(self):
        root = (1, 1, 1, 1)
        self.assertEqual(Q(o.mass(3, root), 8 * 4**6), Q(9, 32))
        for _, lo, hi in o.children(3, root):
            self.assertEqual(o.mass(3, lo) + o.mass(3, hi), o.mass(3, root))

    def test_prepayment(self):
        data = o.evaluate(threshold(2), (o.EXPORT,))
        item = data["scenarios"][0]
        self.assertEqual(
            item["early"],
            {"before": "1/2", "after": "1/8", "resume": "1/8", "cost": "2"},
        )
        self.assertEqual(item["free"]["cost"], "1")
        self.assertEqual(item["cover"]["cost"], "1")
        self.assertEqual(item["full"]["cost"], "2")
        leaf = [-1, None, None]
        self.assertEqual(data["trees"]["10"], [0, leaf, leaf])

    def test_tie_stops(self):
        data = o.evaluate(threshold(2), ((Q(1, 2), 4, 0),))
        item = data["scenarios"][0]
        self.assertEqual(item["early"], item["free"])
        self.assertEqual(item["free"]["cost"], "1")
        self.assertEqual(item["free"]["after"], "1/8")

    def test_revision_preserves_original_probabilities(self):
        item = o.evaluate(threshold(4), ((Q(1), 1, 0),))["scenarios"][0]
        self.assertEqual(item["early"]["before"], "33/32")
        self.assertEqual(item["early"]["resume"], "1/4")
        self.assertEqual(item["early"]["after"], "25/64")
        self.assertEqual(item["early"], item["free"])

    def test_constant_and_axis_tie(self):
        flat = [[[0, [1]]] * 3 for _ in range(3)]
        result = o.evaluate(flat, (o.EXPORT,))
        self.assertEqual(result["trees"]["01"], [-1, None, None])
        self.assertEqual(result["scenarios"][0]["free"]["cost"], "0")
        parity = [[[0, [(a + b) % 2]] for a in range(3)] for b in range(3)]
        self.assertEqual(o.evaluate(parity, (o.EXPORT,))["trees"]["11"][0], 0)
