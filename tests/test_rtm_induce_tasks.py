import itertools
import random
import unittest

from rtm_induce_lang import program
from rtm_induce_tasks import ANCHORS, Tool, error, held, inputs, split


class TaskTests(unittest.TestCase):
    def test_partition(self):
        train, left, right = split()
        self.assertEqual((len(train), len(left), len(right)), (612, 192, 192))
        self.assertEqual(
            len({tuple(program(c, x) for x in ANCHORS) for c in train + left + right}),
            996,
        )
        edges = lambda codes: {(a, b) for c in codes for a, b in itertools.pairwise(c)}
        seen = edges(train)
        for c in left + right:
            self.assertTrue(held(c))
            self.assertTrue(edges([c]) - seen)

    def test_tool(self):
        rows = inputs(random.Random(10))
        self.assertEqual(len(set(rows)), 10)
        probe = Tool((1, 2, 3), rows)
        for i in (-1, 0, 1, 2, 8, 9, 3.0):
            with self.assertRaises(ValueError):
                probe(i)
        self.assertEqual(probe(4), program((1, 2, 3), rows[4]))
        with self.assertRaises(ValueError):
            probe(5)

    def test_damage(self):
        for g in range(20):
            y = ((), (1,), (-1, 3))
            out = error(random.Random(g), y)
            self.assertEqual(sum(a != b for a, b in zip(out, y, strict=True)), 1)
