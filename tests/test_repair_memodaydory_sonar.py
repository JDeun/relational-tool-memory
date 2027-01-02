"""Hand cases only. The registered grid is run separately."""

import unittest

import rtm_repair_memodaydory_sonar as sonar


class SonarTests(unittest.TestCase):
    def test_flip_and_table(self):
        q = (1, 2, 3, 6)
        self.assertEqual(sonar.positive(q, (1, 0, 0, 0)), 5)
        self.assertEqual(sonar.positive(q, (0, 1, 0, 0)), 11)
        self.assertEqual(sonar.positive(q, (0, 0, 1, 0)), 7)
        self.assertEqual(sonar.positive(q, (0, 0, 0, 1)), 9)

    def test_covariance_and_input_contrast(self):
        u = sonar.UNIT
        dependent = (6, 0, 0, 6)
        self.assertEqual(sonar.compare((0, 12, 0, 0), dependent), (u, 3 * u // 4))
        self.assertEqual(sonar.compare((0, 0, 0, 12), dependent), (u // 2, 3 * u // 4))
        self.assertEqual(sonar.compare((0, 6, 0, 6), dependent), (3 * u // 4,) * 2)
        self.assertEqual(sonar.compare((0, 12, 0, 0), (3, 3, 3, 3)), (3 * u // 4,) * 2)

    def test_joint_scoring_and_same_marginals(self):
        # For input 11 the only negative cell is (G,R)=00.
        # Both products give 5/9, while the true probabilities are 1/3 and 2/3.
        q = (0, 0, 0, 12)
        out = sonar.summarize([q], [(8, 0, 0, 4), (4, 4, 4, 0)])
        self.assertEqual(out["hitGain"], {"sum": "1/3", "mean": "1/6"})
        self.assertEqual(out["maxHitGain"], "1/3")
        self.assertEqual(out["brierReduction"], {"sum": "5/81", "mean": "5/162"})
        self.assertEqual(out["changed"]["bothStrict"], 1)
        self.assertEqual(out["strictSplitGroupsByQGRMarginals"], 1)
        first, second = out["examples"]["sameMarginals"]
        self.assertEqual((first["jointAction"], second["jointAction"]), (0, 1))
        self.assertEqual(first["productPositive"], second["productPositive"])

    def test_ties_choose_zero(self):
        q = (0, 0, 0, 12)
        out = sonar.summarize([q], [(6, 2, 2, 2), (5, 4, 3, 0)])
        self.assertEqual(
            out["changed"],
            {"total": 2, "jointTie": 1, "productTie": 1, "bothStrict": 0},
        )
        self.assertEqual(out["hitGain"]["sum"], "1/6")

    def test_strict_positive_change(self):
        row = sonar.example((4, 0, 0, 8), (4, 4, 4, 0))
        self.assertEqual(
            (row["jointPositive"], row["productPositive"]), ("5/9", "13/27")
        )
        self.assertEqual((row["jointAction"], row["productAction"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
