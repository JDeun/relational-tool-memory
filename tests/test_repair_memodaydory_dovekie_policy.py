import unittest
from fractions import Fraction as Q

import numpy as np
import rtm_repair_memodaydory_dovekie_policy as p


class DovekiePolicyTest(unittest.TestCase):
    def test_forced_and_optional_checks(self):
        self.assertEqual((len(p._RULES), len(p._FIRST), len(p._ALWAYS)), (38, 4, 16))
        sensor = p.tp._sensor([(0, 0, 0), (1, 1, 1)])
        d = Q(2, 5)
        rows = p._alternatives(d, (Q(0), Q(1)), sensor)
        self.assertEqual(rows["joint"][:3], (0, 0, 0))
        self.assertEqual(rows["safe"], rows["joint"])
        self.assertEqual(rows["driftOnly"][:3], (1, 0, 0))
        self.assertEqual(rows["driftOnly"][-4:], (0, 0, 1, 1))
        self.assertEqual(rows["robust"][:3], (0, 0, 0))
        laws = tuple(p.tp._law(d, d, x, sensor) for x in (Q(0), d))
        self.assertEqual(rows["robust"][3:9], p.tp._table(laws)[3:9])

    def test_ask_second_only_when_first_is_ambiguous(self):
        sensor = p.tp._sensor([(0, 0, 0), (1, 0, 1), (1, 1, 1)])
        law = p.tp._law(Q(0), Q(1, 3), Q(0), sensor)
        table = p._table((law,))
        self.assertEqual(table, p.tp._table((law,)))
        self.assertEqual(table[:3], (1, 1, 0))
        self.assertEqual(table[-4:], (0, 1, 1, 1))

    def test_mismatched_marginals(self):
        a = ((Q(1), Q(0)),) + ((Q(0), Q(0)),) * 3
        with self.assertRaises(ValueError):
            p._table((a, a[::-1]))

    def test_small_paired_request(self):
        a = [(j, bit, 0) for j, bit in enumerate((0, 0, 1, 1))]
        b = [(j, bit, 0) for j, bit in enumerate((1, 0, 1, 0))]
        history = {
            "tools": [0, 1],
            "events": [[a, b]] * 8,
            "refs": [[[(0, 0)], [(1, 1)]]] * 8,
            "cal": [[(0, 0, 0), (1, 1, 1)]] * 8,
        }
        train = {"forced": [[0, 1], [1, 0]], "drift": [[0, 0], [0, 0]]}
        scores = np.array([[-1.0, -1.0], [1.0, 1.0]])
        result = p.policies(train, history, history, scores, scores)
        self.assertEqual(set(result), set(p.NAMES))
        for table in result.values():
            self.assertEqual(table.shape, (2, 2, 13))
            self.assertFalse(table.any())
        with self.assertRaises(ValueError):
            p.policies(train, history, history, scores, scores * np.nan)
