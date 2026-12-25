"""Checks of isolated probe choices, information bounds and edit parity."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_triple_audit as a
from rtm_repair_memodaydory_triple_audit import run


class Triad(unittest.TestCase):
    def test_ambiguous(self):
        tests = np.asarray([[1, 1], [1, 1], [0, 0], [0, 1]])
        truth = np.asarray([[1, 1], [0, 1], [0, 0], [0, 1]])
        result = a.ambiguity(tests, truth)
        self.assertEqual(result["unresolvedCauses"], 2)
        self.assertEqual(result["unresolvedRelations"], 2)
        self.assertEqual(result["minTotalErrorsAtFullCoverage"], 1)
        self.assertEqual(len(result["examples"]), 1)
        self.assertEqual(a.ambiguity(tests, tests)["unresolvedRelations"], 0)

    def test_revisions(self):
        x = np.asarray([[0, 0], [1, 0], [0, 1]])
        y = np.asarray([[1, 0], [0, 0], [1, 1]])
        h = [(0, 0), (1, 0)]
        self.assertEqual(a.revise(h, x, y, (1, (1, 0))), [2, 2, 0])
        self.assertEqual(a.rebuild([(0, 1), (1, 1)], x, y), (0, (-1, -1)))
        with self.assertRaises(ValueError):
            a.revise(h, x, y, (1, (0, 1)))

    def test_metrics(self):
        log = np.full((3, 4, 2), -1)
        log[:, 0] = np.asarray([[1, 1], [1, 0], [1, 1]])
        bits = np.asarray([[1, -1], [0, 0], [1, -1]])
        masks = np.asarray([5, 2, 5])
        y = np.asarray([[1, 1], [0, 1], [1, 0]])
        stats = a.metrics(log, masks, bits, y)
        self.assertEqual(stats["scores"], [4, 1, 2])
        self.assertEqual(stats["unknown"], 2)
        self.assertEqual(stats["wrong"], 1)
        self.assertEqual(stats["totalCalls"], 3)
        self.assertEqual(stats["resolvedAll"], 1)

    def test_disjoint_and_shared(self):
        pairs = [t for pair in run.REQUESTS for t in pair]
        self.assertEqual(len(set(pairs)), 10)
        self.assertEqual(len(set(run.TESTS)), 10)
        self.assertTrue(all(x.bit_count() == 2 for x in pairs))
        self.assertTrue(all(x.bit_count() == 3 for x in run.TESTS))
        with patch.object(run.tool, "trial", return_value=0) as invoke:
            reply = run.environment(0)
            self.assertEqual(reply(0), 0)
            self.assertEqual(reply(0), 0)
            invoke.assert_called_once_with(0, run.TESTS[0])
