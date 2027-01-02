import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_equinox as e


class EquinoxTest(unittest.TestCase):
    def test_reversal(self):
        self.assertEqual(e.after("upstream", Q(3, 4)), Q(3, 4))
        self.assertEqual(e.after("downstream", Q(3, 4)), Q(1, 4))
        with self.assertRaises(ValueError):
            e.after("upstream", Q(9, 8))

    def test_skip_on_exact_audit_tie(self):
        # Conditional on opposing reports, the correlation magnitude is
        # 3/128 under U and 6/128 under D. Two costs break even at 4/128.
        up, down = e.p.branches(((64, 3), (64, -3)), "+-")
        self.assertEqual(e.plan(up, down, Q(1, 3)), (0,))
        self.assertEqual(e.plan(up, down, Q(3, 8)), (1, -1))
        self.assertEqual(e.plan(up, down, Q(1, 4)), (0,))

    def test_known_sign_ignores_audits(self):
        result = e.evaluate([((2, 2), (0, 0))], 2)
        for row in result["rows"]:
            for method in e.METHODS:
                self.assertEqual(
                    row[method], {"H": 1, "checks": 1, "audit": 0, "net": Q(126, 128)}
                )
        for v in result["crossings"].values():
            self.assertIsNone(v["net_break_even"])

    def test_analytical_crossing(self):
        # A gain of 1/8 if unchanged and loss of 3/8 after a switch.
        row = e.crossing(Q(1, 8), -Q(3, 8))
        self.assertEqual(row["net_break_even"], Q(1, 4))
        self.assertEqual(e.crossing(0, -1)["net_break_even"], 0)
        self.assertIsNone(e.crossing(0, 0)["net_break_even"])

    def test_transition_limits(self):
        table = e.endpoints([((64, 3), (64, -3))], 128)
        for prev in e.p.WORLDS:
            for h, name in ((0, "trust"), (Q(1, 2), "ignore"), (1, "reverse")):
                s = e.scenario(table, prev, h)
                self.assertEqual(s[name], s["hazard"])
            initial = e.scenario(table, prev, 0)
            flipped = e.scenario(table, prev, 1)
            self.assertEqual(initial["trust"]["audit"], flipped["trust"]["audit"])
