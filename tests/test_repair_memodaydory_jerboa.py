import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_jerboa as j


class JerboaTest(unittest.TestCase):
    def test_reset_coin_is_not_disagreement(self):
        law = j.distribution("strong", [Q(1)] * 4)
        self.assertEqual(law[-1, 1, True], Q(15, 64))
        self.assertEqual(law[1, -1, True], Q(15, 64))
        row = j.replay("strong", law, 1)
        self.assertEqual(row["fresh"], Q(13, 32))
        self.assertEqual(row["resets"], Q(13, 32))
        self.assertEqual(row["trust"], Q(15, 64))
        self.assertEqual(row["fixes"] - row["losses"], Q(15, 512))
        self.assertEqual(row["cost"], j.FIRST + j.RESET * Q(13, 32))

    def test_hidden_and_visible_conditioning(self):
        self.assertEqual(j.device("by_x", (0, 1)), (1, 0, 0, 1))
        law = j.distribution("weak", j.device("by_ef", (0, 0, 1, 0)))
        self.assertEqual(law[-1, 1, True], Q(5 * 1 * 7, 8**3))
        self.assertEqual(law[1, -1, True], 0)

    def test_no_fresh_observation(self):
        tables = {w: j.distribution(w, [Q(0)] * 4) for w in j.HIT}
        bound = j.optimum(tables)
        self.assertEqual(bound["ordinary_forced"], j.BASE - j.FIRST)
        self.assertEqual(bound["upper"], j.BASE)
        for w, law in tables.items():
            self.assertEqual(j.replay(w, law, 0)["reads"], 0)
            row = j.replay(w, law, 2)
            self.assertEqual(row["net"], j.BASE - j.FIRST - j.RESET)
            self.assertEqual(row["copied"], 1)

    def test_endpoint_independence(self):
        row = j.endpoints(Q(1, 3), "constant", 2)
        self.assertEqual(row["p"], {"weak": (1,), "strong": (Q(1, 3),)})
        self.assertEqual(row["mean"]["reads"], 2)

    def test_invalid(self):
        for values in ((1,), (-1, 0), (2, 1)):
            with self.assertRaises(ValueError):
                j.device("by_x", values)
        with self.assertRaises(ValueError):
            j.replay("weak", {}, True)
