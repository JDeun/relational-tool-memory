import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_forecastle as f


class Forecastle(unittest.TestCase):
    def test_indistinguishable_pair(self):
        self.assertEqual(f.q(Q(3, 8), Q(0)), f.q(Q(1, 4), Q(1, 4)))
        self.assertEqual(f.q(Q(3, 8), Q(0)), Q(3, 8))

    def test_joint_mass_not_conditional(self):
        state = (Q(3, 4), Q(0))
        score = f.terminal({state: Q(1, 2)}, 0)
        self.assertEqual(score, f.Score(Q(3, 8), Q(3, 32), 0, 0, Q(1, 2)))
        self.assertEqual(f.audit({state: Q(1, 2)}, "E", 0), score)

    def test_perfectly_clean_readout_is_still_a_different_tool(self):
        masses = {(Q(1, 4), Q(0)): Q(1, 2), (Q(3, 4), Q(0)): Q(1, 2)}
        mass, scores = f.inspect(masses)
        self.assertEqual(mass, 1)
        self.assertEqual(scores["stop"].hit, Q(1, 2))
        self.assertEqual(scores["stop"].changed, 0)
        self.assertEqual(scores["stop"], scores["E"])
        self.assertEqual(scores["Z"].hit, Q(5, 8))
        self.assertEqual(scores["Z"].changed, Q(1, 2))
        self.assertEqual(scores["Z"].brier, Q(15, 64))
        self.assertEqual(f.select(mass, scores, Q(1, 8), "hit"), "stop")
        self.assertEqual(f.select(mass, scores, Q(1, 16), "hit"), "Z")
        self.assertEqual(f.select(mass, scores, Q(1, 16), "brier"), "stop")

    def test_reference_channel_reduces_error_uncertainty(self):
        masses = {(Q(1, 2), Q(0)): Q(1, 2), (Q(1, 2), Q(1, 4)): Q(1, 2)}
        _, scores = f.inspect(masses)
        self.assertEqual(scores["Z"], scores["stop"])
        self.assertEqual(scores["E"].changed, 0)
        self.assertLess(scores["E"].eMSE, scores["stop"].eMSE)
        self.assertEqual(scores["E"].pMSE, 0)

    def test_count_includes_order(self):
        m = f.count_mass(2, 1)
        self.assertEqual(m[Q(1, 2), Q(1, 4)], Q(1, 56))
        self.assertEqual(
            sum(f.count_mass(2, j)[Q(7, 8), Q(0)] for j in (0, 1, 2)), Q(1, 28)
        )


if __name__ == "__main__":
    unittest.main()
