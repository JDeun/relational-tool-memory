"""Small exact checks for GUILLEMOT. The registered grid is not run."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_guillemot as g


class Guillemot(unittest.TestCase):
    def test_known_opposite_commands(self):
        # A=0, B=1, so the answer is exactly the physical source.
        for error in (1, 15):
            cells = g.joint(4, 0, error, (0, 8), 1)
            p = g.evaluate(1, cells)
            self.assertEqual(p.nets, (F(1, 2), F(59, 64), F(31, 64), F(31, 64)))
            self.assertEqual(p.responses(0), (0,))
            self.assertEqual(p.responses(1), (0, 1) if error == 1 else (1, 0))

    def test_partial_reading_and_nontrivial_ending(self):
        # P(command=1)=3/4*1/2+1/4*1/3=11/24. P(Y=1)=1/8+11/48.
        x = F(1, 3)
        cells = g.joint(2, 4, 6, (1, 5), x)
        self.assertEqual(F(cells[0][1], 3 * g.DEN), F(17, 48))
        self.assertEqual(g.evaluate(x, cells).nets[0], F(31, 48))
        self.assertEqual(F(sum(cells[6]), 3 * g.DEN), F(3, 8))

    def test_strict_endpoints_miss_interior(self):
        # At x=0 and x=1 skip, but at x=1/2 buy B.
        args = 7, 0, 6, (0, 8)
        rows = g.points(*args)
        mid = g.evaluate(F(1, 2), g.joint(*args, F(1, 2)))
        self.assertEqual(mid.winner(), 3)
        self.assertEqual(mid.nets[0], F(9, 16))
        self.assertEqual(mid.nets[3], F(13, 16))
        self.assertEqual(rows[0].winner(), 0)
        self.assertEqual(rows[-1].winner(), 0)
        verdict = g.assess(rows)
        self.assertIsNone(verdict.certified)
        self.assertGreaterEqual(verdict.loss, F(1, 4))
        self.assertIn(F(4, 7), [p.x for p in rows])
        self.assertEqual(next(p for p in rows if p.x == F(4, 7)).responses(0), (0,))

    def test_constant_per_response(self):
        # The first command dominantly determines the answer, and observing
        # that command dominates the other options, regardless of x.
        rows = g.points(1, 4, 1, (0, 8))
        verdict = g.assess(rows)
        self.assertEqual(verdict.omit, 2)
        self.assertEqual(rows[0].responses(2), (0, 1))
        self.assertEqual(rows[-1].responses(2), (0, 1))
        self.assertEqual(g.assess(g.points(1, 0, 6, (0, 8))).omit, 0)

    def test_strictness_and_action_only(self):
        # Hand-built piecewise linear scores to isolate tie classification.
        def point(x, v):
            return g.Point(x, (v, F(1, 2), 0, 0), (int(x > F(1, 2)),) * 7)

        left, right = point(0, 1), point(1, 1)
        rows = [left, point(F(1, 2), F(1, 2)), right]
        tied = g.assess(rows)
        self.assertIsNone(tied.certified)
        self.assertEqual(tied.loss, 0)
        stats = g.counts()
        g.record(stats, rows, tied)
        self.assertEqual(stats["tieOnly"], 1)
        different = g.assess([left, point(F(1, 2), F(3, 4)), right])
        self.assertEqual(different.certified, 0)
        self.assertIsNone(different.omit)
        self.assertIsNone(g.assess([point(0, F(1, 2)), right]).endpoint)
