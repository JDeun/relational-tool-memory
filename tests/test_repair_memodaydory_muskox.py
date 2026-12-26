import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_muskox as m


class MuskoxTest(unittest.TestCase):
    def test_copied_sign_and_weak_invariance(self):
        for law in ("nominal", "request"):
            table = m.distribution("strong", law, Q(1))
            self.assertEqual(table[1, 1, 1, 1], Q(85, 128))
            self.assertEqual(table[-1, -1, -1, -1], Q(43, 128))
            self.assertEqual(table[1, 1, -1, 1], 0)
            self.assertEqual(
                m.distribution("weak", law, Q(1)), m.distribution("weak", law, Q(0))
            )

    def test_sticky_coin(self):
        # Three disagreements with the initial sign require every draw to be fresh.
        key = (1, -1, -1, -1)
        fresh = m.distribution("strong", "nominal", Q(0))[key]
        self.assertGreater(fresh, 0)
        for mode, n in (("nominal", 1), ("request", 3)):
            row = m.distribution("strong", mode, Q(1, 4))
            self.assertEqual(row[key], fresh * Q(3, 4) ** n)

    def test_sign_order_private_mixture_and_forcing(self):
        mix = [("1/4", 1), ("3/4", [1, [0, 1]])]
        table = {(-1, 1, 1, 1): Q(1, 3), (1, -1, 1, 1): Q(2, 3)}
        for force, expected in ((False, Q(5, 4)), (True, 4)):
            policy = m.compile_mix(mix, 4, force=force)
            row = m.replay(table, policy, "strong", Q(1, 512))
            self.assertEqual(row["trust"], Q(1, 2))
            self.assertEqual(row["hit"], Q(7, 8))
            self.assertEqual(row["reads"], expected)
            self.assertEqual(row["net"], Q(7, 8) - expected * Q(1, 512))

    def test_only_one_endpoint_worst(self):
        policy = m.compile_mix([(1, [0, [1, 0]])], 2)
        tables = {
            h: {w: m.distribution(w, "nominal", h) for w in m.WORLD}
            for h in (Q(0), Q(1, 3), Q(1))
        }
        row = m.summarize(policy, tables, Q(0), True)
        self.assertEqual(row["worst_h"], ["1"])
        self.assertEqual(row["worst"], row["points"]["1"]["mean"]["net"])

    def test_limits(self):
        for mix in ([], [(2, 0)], [(-1, 1), (2, 0)], [(1, [1, [0, 0]])], [(1, True)]):
            with self.assertRaises(ValueError):
                m.compile_mix(mix, 1)
        with self.assertRaises(ValueError):
            m.compile_mix([(1, 1)], 3, force=True)
