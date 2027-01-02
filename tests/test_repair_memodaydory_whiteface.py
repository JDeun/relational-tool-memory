"""Hand-selected examples of sorted-interval vote traversal."""

import unittest

import rtm_repair_memodaydory_whiteface as w


class TestWhiteface(unittest.TestCase):
    def test_alternating(self):
        votes = (1, 0, 1, 0, 1)
        expected = w.Trace((2, 1, 3, 4, 0), 5, True)
        self.assertEqual(w.interval(votes, 3, range(5)), expected)
        self.assertEqual(w.reference(votes, 3, (5, 4, 3, 2, 1)), expected)

    def test_reject_early(self):
        votes = (1, 1, 0, 0, 0)
        self.assertEqual(w.interval(votes, 3, range(5)), w.Trace((2, 3, 4), 3, False))
        self.assertEqual(w.in_order(votes, 3), w.Trace((0, 1, 2, 3, 4), 5, False))

    def test_tied_scores(self):
        votes = (1, 1, 0, 0)
        scores = (3, 5, 3, 1)
        expected = w.Trace((0, 1), 2, True)
        self.assertEqual(w.reference(votes, 2, scores), expected)
        self.assertEqual(w.interval(votes, 2, (1, 0, 2, 3)), expected)

    def test_boundaries(self):
        self.assertEqual(w.interval((1, 0), 1, (0, 1)), w.Trace((0,), 1, True))
        self.assertEqual(w.interval((1, 0), 2, (0, 1)), w.Trace((1,), 1, False))
