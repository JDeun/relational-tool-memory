import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_pikeperch as p


class SmallChecks(unittest.TestCase):
    def test_perfect_sharing(self):
        self.assertEqual(
            p.normalize(p.prior(Q(1))), (Q(3, 4), 0, 0, 0, 0, 0, 0, Q(1, 4))
        )
        self.assertEqual(p.TARGETS[7], (-1, -1, 1, -1))
        self.assertEqual(p.TARGETS[0], (1, 1, 1, -1))

    def test_undo_opposite_reports(self):
        w = p.prior(Q(1, 3))
        after = p.observe(p.observe(w, 4, 1), 4, 0)
        self.assertEqual(p.normalize(after), p.normalize(w))

    def test_frozen_stop(self):
        w = p.prior(Q(1))
        plan = p.solve(w, 4, Q(5))
        self.assertEqual(plan.first, p.STOP)
        self.assertEqual(p.answer(plan, ()), (1, 1, 1, -1))
        self.assertEqual(p.evaluate(plan, w), p.Score(Q(7, 2), Q(3, 4), Q(0)))

    def test_fixed_double(self):
        w = p.prior(Q(2, 5))
        plan, _, value = p.optimize(w, 1, Q(1, 7), "fixed_two")
        self.assertEqual(plan.on_zero, plan.on_one)
        score = p.evaluate(plan, w)
        self.assertEqual(score.calls, 2)
        self.assertEqual(score.all_hits, score.hits)
        self.assertEqual(score.net(Q(1, 7)), value)

    def test_tied_prediction(self):
        self.assertEqual(p.predict((1,) * 8), (1, 1, 1, 1))
