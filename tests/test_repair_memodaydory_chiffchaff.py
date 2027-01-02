import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_chiffchaff as c


class Hand(unittest.TestCase):
    def test_flip_one_and_replay(self):
        self.assertEqual(c.binomial(2, 2), (36, 24, 4))
        self.assertEqual(c.edit_indices(2, 2), (6, 2))
        self.assertEqual(c.replay(2), ((F(1, 4), F(1, 2)), (F(1, 2), F(3, 4))))

    def test_update_and_fallback(self):
        fresh = (1, 2)
        masses = c.distribution((3, 1), fresh)
        self.assertEqual(c.odds(masses, fresh, F(1, 4)), (10, 12))
        self.assertEqual(c.odds((3, 0, 0, 0), (2, 0), F(1)), (2, 0))

    def test_signal_and_answer(self):
        # Paid after passive B. It changes the answer only on a positive reply.
        self.assertEqual(c.selected((0, 0), 1, 1), (False, 0))
        paid, answer, either = c.changes(6, 6, 0, (0, 0), (0, 3))
        self.assertEqual(F(paid, c.f.UNIT), F(15, 32))
        self.assertEqual(F(answer, c.f.UNIT), F(15, 64))
        self.assertEqual(either, paid)

    def test_affine_rule_intervals(self):
        rates = [F(k, 8) for k in range(9)]
        masses = (1, 0, 0, 1)
        actual = c.policies(6, 6, rates, masses, (1, 1))
        expected = [c.f.policy(6, 6, (8 - k, k)) for k in range(9)]
        self.assertEqual(actual, expected)
        self.assertEqual(actual[-2], (0, 0))

    def test_no_observations(self):
        t = c.tables(6, 6, 0, (1,), history=0)
        row = c.assess(t, 1, 2, 6)
        self.assertEqual(row[1], (0, 0, 0))
        for net, paid, loss, delta in row[0]:
            self.assertEqual(net, F(1385 + 1265, 4096))
            self.assertEqual(paid, F(15, 32))
            self.assertEqual(loss, 0)
            self.assertEqual(delta, 0)
        self.assertEqual(c.summarize([row])["vsHalf"]["tie"], 1)

    def test_one_history_edit(self):
        # Eight flips indicate h=9/10. Editing one gives 8/10. A historical
        # disagreement forces a past independent law. Only that history
        # crosses the 1/8 threshold for buying after a positive passive bit.
        table = c.tables(6, 6, 0, (8,), history=1)
        _, edits = c.assess(table, 8, 8, 0)
        history = F(1, 2) * F(120, 256)
        self.assertEqual(
            edits, (history * F(15, 32), history * F(15, 64), history * F(15, 32))
        )
