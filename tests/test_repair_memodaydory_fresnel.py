import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_fresnel as f


class FresnelTest(unittest.TestCase):
    def test_channel(self):
        rows, scale = f.channel(Q(0))
        self.assertEqual(scale, 64)
        self.assertEqual(rows["++"], (49, 1))
        self.assertEqual(rows["--"], (1, 49))
        for c in (Q(1, 8), Q(1, 2)):
            rows, scale = f.channel(c)
            self.assertEqual(tuple(map(sum, zip(*rows.values()))), (scale, scale))
            self.assertEqual(rows["+-"], (scale * 7 // 64,) * 2)
        self.assertEqual(rows["++"], (50, 50))
        with self.assertRaises(ValueError):
            f.channel(Q(-1, 8))

    def test_two_signs(self):
        # A synthetic state where Z reveals F exactly once D is known.
        # On ++ the two unnormalized weights are 3*49 and 1*1.
        states = (3, 3, 3, 3, 3), (1, -1, 1, -1, 1)
        cases = list(f.observe((), *states, f.channel(Q(0))[0], f.den.forms("F")))
        plus, pm, mp, minus = cases
        self.assertEqual((plus.mass, plus.errors), (148, 1))
        self.assertEqual(plus.base, 147 * 128 - 148 * 2)
        self.assertEqual(plus.gain, 128 - 148)
        self.assertEqual((pm.mass, mp.mass), (28, 28))
        self.assertEqual((pm.errors, mp.errors), (7, 21))
        self.assertEqual(pm.gain, mp.gain)
        self.assertEqual(minus.errors, 3)
        self.assertEqual(sum(x.errors for x in cases), 32)

    def test_audit_useless_without_decision_change(self):
        # Same conditional law for both D signs, even on disagreeing reports.
        row = (1, 0, 0, 0, 0)
        for kind in ("F", "joint"):
            cases = list(
                f.observe((), row, row, f.channel(Q(1, 8))[0], f.den.forms(kind))
            )
            self.assertEqual(len(cases), 4)
            self.assertTrue(all(x.gain == -x.mass for x in cases))
            self.assertIsNone(
                f.inversion(f.ranks(cases)["error"], sum(x.mass for x in cases))
            )

    def test_boundary_tie(self):
        a = f.Case((), "++", 2, 1, 128, 2)
        b = f.Case((), "+-", 4, 2, 256, -4)
        c = f.Case((), "--", 2, 0, 128, 0)
        for cases in ((a, b, c), (c, b, a)):
            ranked = f.ranks(cases)
            # Error ranking selects a third of each of a and b.
            err = f.allocate(ranked["error"], Q(1, 4), 8, Q(1, 2))
            self.assertEqual(err["detected"], Q(1, 8))
            self.assertEqual(err["delta"], -Q(1, 1536))
            gain = f.allocate(ranked["value"], Q(1, 4), 8, Q(1, 2))
            self.assertEqual(gain["delta"], Q(1, 512))
            random = f.allocate(ranked["random"], Q(1, 4), 8, Q(1, 2))
            self.assertEqual(random["detected"], Q(3, 32))

    def test_strict_reversal(self):
        a = f.Case((), "++", 2, 1, 128, 2)
        b = f.Case((), "+-", 4, 2, 256, -4)
        c = f.Case((), "--", 2, 0, 128, 0)
        self.assertIsNone(f.inversion(f.ranks((a, b))["error"], 6))
        witness = f.inversion(f.ranks((a, b, c))["error"], 8)
        self.assertEqual(witness["higher_error"]["reports"], "+-")
        self.assertEqual(witness["higher_gain"]["reports"], "--")

    def test_exact_fractional_quota(self):
        x = f.Case((), "++", 3, 2, 192, 6)
        out = f.allocate([[x]], Q(1, 7), 3, Q(1, 2))
        self.assertEqual(out["detected"], Q(2, 21))
        self.assertEqual(out["net"], Q(1, 2) + Q(1, 448))
        with self.assertRaises(ValueError):
            f.allocate([[x]], Q(2), 3, Q(1, 2))

    def test_fair_uninformative_reports(self):
        # Under a fair common flip both reports together leave D uniform.
        # Without an audit stop at 1/2, with an audit learn F via Z.
        pair = ((), (1, 1, 1, 1, 1), (1, -1, 1, -1, 1))
        out = f.compare([pair], 2, Q(1, 2), "F")
        self.assertEqual(out["no_audit"], Q(63, 128))
        self.assertEqual(out["always_audit"], Q(125, 128))
        for b in out["budgets"]:
            for rule in f.RULES:
                self.assertEqual(b[rule]["delta"], b["quota"] * Q(62, 128))
                self.assertEqual(b[rule]["detected"], b["quota"] / 2)
