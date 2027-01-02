import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_indium as i


class TestIndium(unittest.TestCase):
    def test_double_reversal(self):
        self.assertEqual(
            i.enumerate_products(F(1), F(1)),
            {"N": F(1, 4), "P": F(-1, 4), "C": F(-4, 9)},
        )

    def test_one_direction_lost(self):
        self.assertEqual(
            i.enumerate_products(F(1, 2), F(1, 8)), {"N": 0, "P": 0, "C": F(1, 3)}
        )

    def test_product_identification(self):
        grid = {(F(1, 2), d): i.formula(F(1, 2), d) for d in [F(0), F(1)]}
        p = i.profile(grid, "NP")
        self.assertEqual(p["classes"], 1)
        self.assertEqual(p["unique_pairs"], 0)
        self.assertEqual(p["unique_alpha"], 2)
        self.assertEqual(p["unique_beta"], 0)
        self.assertEqual(p["beta_classes_alpha_half"], 1)
        self.assertEqual(i.profile(grid, "PC")["unique_pairs"], 2)

    def test_fair_split(self):
        for mean in (F(-1, 2), F(1, 2)):
            self.assertEqual(i.direction(mean, 2)["error"], "1/4")
            self.assertEqual(i.direction(mean, 2)["tie"], "3/8")
            self.assertEqual(i.direction(mean, 3)["error"], "5/32")

    def test_undefined_direction(self):
        result = i.direction(F(0), 4)
        self.assertIsNone(result["error"])
        self.assertEqual(result["truth"], "no_direction")
        self.assertEqual(result["predict_above_half"], "1/2")

    def test_degenerate(self):
        self.assertEqual(i.direction(F(-1), 2)["error"], "0")
        with self.assertRaises(ValueError):
            i.direction(F(0), 0)


if __name__ == "__main__":
    unittest.main()
