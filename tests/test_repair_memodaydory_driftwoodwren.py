import unittest

import rtm_repair_memodaydory_driftwoodwren as x


class TestMargin(unittest.TestCase):
    def test_ties(self):
        scores = [(a, b) for a in range(-3, 4) for b in range(-3, 4)]
        weights = [(3, 1), (1, 3), (4, 4), (8, 8), (2, 1)]
        self.assertEqual(
            x.positive_sum(scores, weights),
            sum(max(0, a * q + b * p) for a, b in scores for p, q in weights),
        )

    def test_short(self):
        for t in (1, 2):
            v, _, _ = x.exact(t)
            self.assertEqual(v, sorted(v))

    def test_swap(self):
        a = [(3, -2), (-2, 0), (-3, 1)]
        w = [(1, 2), (3, 4)]
        self.assertEqual(
            x.positive_sum(a, w),
            x.positive_sum([v[::-1] for v in a], [v[::-1] for v in w]),
        )
