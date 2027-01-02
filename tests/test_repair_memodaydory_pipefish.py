import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_pipefish as f


class Pipefish(unittest.TestCase):
    def test_factorization(self):
        law = {(1, 1, 1): Q(1, 2), (-1, -1, -1): Q(1, 2)}
        self.assertEqual(f.separate(law), dict.fromkeys(f.BITS, Q(1, 8)))

    def test_noiseless(self):
        law = {(1, -1, 1): Q(1)}
        self.assertEqual(f.choices(f.targets(law, 1)), ((-1, 1),))
        self.assertEqual(f.choices(f.targets(law, 2)), ((1, 1),))

    def test_action_ties(self):
        law = dict.fromkeys(f.ANSWERS, Q(1, 4))
        self.assertEqual(f.choices(law), f.ANSWERS)
        self.assertEqual(f.choices(law, True), f.ANSWERS)

    def test_different_goals(self):
        law = dict(zip(f.ANSWERS, (Q(2, 8), Q(2, 8), Q(1, 8), Q(3, 8))))
        self.assertEqual(f.choices(law), ((-1, -1),))
        self.assertEqual(f.choices(law, True), ((1, -1), (-1, -1)))

    def test_uniform_tie_scoring(self):
        law = dict(zip(f.ANSWERS, (Q(1, 8), Q(2, 8), Q(2, 8), Q(3, 8))))
        scores = f.reward(law, f.ANSWERS, ((1, -1),))
        self.assertEqual(scores["joint_uniform_ties"], Q(1, 4))
        self.assertEqual(scores["joint"], Q(1, 8))
        self.assertEqual(scores["same_as_n0"], 0)

    def test_independent_pair(self):
        self.assertEqual(f.old_pair("unrelated"), dict.fromkeys(f.ANSWERS, Q(1, 4)))

    def test_unpaired_symmetry(self):
        self.assertEqual(
            f.fresh("reverse", 1)[1, 1, -1], f.fresh("reverse", -1)[-1, -1, 1]
        )
