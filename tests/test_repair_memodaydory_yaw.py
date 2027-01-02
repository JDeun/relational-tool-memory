import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_yaw as y


class TestYaw(unittest.TestCase):
    def test_xor_witness(self):
        cases = y.witness()
        self.assertEqual(cases["Z"]["H"], Q(1, 2))
        self.assertEqual(cases["E"]["H"], Q(1, 2))
        self.assertEqual(cases["xor"]["H"], Q(337, 512))
        self.assertEqual(cases["full"]["net"], Q(329, 512))
        self.assertEqual(cases["full"]["checks"], 2)
        self.assertEqual(cases["actions"][:3], [1, 2, 2])

    def test_single_known_state(self):
        rows = y.law((8, 0, 0, 0, 0, 0), y.kernel(0))
        self.assertEqual(rows[0], tuple(x * (y.TOTAL // 64) for x in (49, 7, 1, 7)))
        for kind, val in (("F", Q(7, 8)), ("Z", Q(25, 32)), ("joint", Q(49, 64))):
            scores, policy = y.solve(rows, kind)
            self.assertEqual(scores["full"].public()["J"], val)
            self.assertEqual(scores["full"], scores["none"])
            self.assertEqual(policy[0][0], 0)
            self.assertEqual(y.solve(rows, kind, policy), scores["full"])

    def test_fixed_polarity_across_probes(self):
        rows = y.law((8, 0, 0, 0, 0, 0), y.kernel(4))
        # Either two errors at rate 1/8 or two at rate 7/8.
        self.assertEqual(Q(sum(rows[4]), y.TOTAL), Q(1, 2))
        self.assertEqual(Q(sum(rows[20]), y.TOTAL), Q(25, 64))

    def test_wrong_polarity_policy(self):
        weights = (8, 0, 0, 0, 0, 0)
        _, policy = y.solve(y.law(weights, y.kernel(0)), "Z")
        flipped = y.law(weights, y.kernel(8))
        self.assertEqual(y.solve(flipped, "Z", policy).public()["H"], Q(7, 32))
        self.assertEqual(y.solve(flipped, "Z")[0]["full"].public()["H"], Q(25, 32))

    def test_joint_tie_and_payoff(self):
        score, ans = y.stop((4, 4, 4, 4))
        self.assertEqual(ans, 0)
        self.assertEqual(score, y.Score(16, 4, 0))
        self.assertEqual(score.net(), 128 * 6)
        _, single = y.stop((4, 4))
        self.assertEqual(single, 0)

    def test_all_policies_have_normalized_conditionals(self):
        rows = y.law((1, 2, 1, 2, 1, 1), y.kernel(1))
        for kind in y.KINDS:
            scores, policy = y.solve(rows, kind)
            self.assertEqual(y.solve(rows, kind, policy), scores["full"])
            self.assertTrue(
                all(s.net() <= scores["full"].net() for s in scores.values())
            )
            for s in scores.values():
                m = s.public()
                self.assertEqual(m["net"], (m["H"] + m["J"]) / 2 - m["checks"] / 128)


if __name__ == "__main__":
    unittest.main()
