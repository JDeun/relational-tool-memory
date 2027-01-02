import random
import unittest

from rtm_induce_tasks import ANCHORS, inputs
from rtm_induce_transfer import classify, extra_rows, select


class TransferTests(unittest.TestCase):
    def test_inputs(self):
        g = random.Random(71)
        rows = inputs(g)
        new = extra_rows(g, rows)
        self.assertEqual(len(set(new)), 64)
        self.assertFalse(set(new) & (set(rows) | set(ANCHORS)))
        self.assertTrue(all(1 <= len(v) <= 7 for r in new[:32] for v in r))
        self.assertTrue(all(8 <= len(v) <= 16 for r in new[32:] for v in r))

    def test_selection(self):
        rows = (((1, 2), (3,)),) * 8 + (((1, 1), (2,)),) * 2
        record = {
            "attempts": [[0], [1]],
            "adjust": [],
            "after": [[1, 1], [1, 1]],
            "check": None,
        }
        code, n = select(rows, ((1, 2),) * 3, record)
        self.assertEqual((code, n), ((), 1))
        code, n = select(rows, ((2, 1),) * 3, record)
        self.assertEqual((code, n), ((0,), 1))

    def test_counterexample(self):
        targets = [((2, 2), (1, 2)), ((1,), (2,))]
        other = [((3, 2), (0,))] * 64
        r = classify((), (0,), targets, other, [(2, 3)] * 64, 1)
        self.assertTrue(r["lost"])
        self.assertFalse(r["both"])
        self.assertEqual(r["errors"], 64)
