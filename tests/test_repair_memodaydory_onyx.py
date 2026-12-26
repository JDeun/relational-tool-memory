"""Hand checks for ONYX boundaries and isolated decisions."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_onyx as o


class SimpleBook:
    mass = 1
    points = o.GRID

    def raw(self, q):
        yes = (128, 0, 0, 127)
        no = (0, 0, 0, -1)
        return yes + no if q >= Q(1, 2) else no + yes


class OnyxTests(unittest.TestCase):
    def test_fractional_pullback(self):
        self.assertEqual(list(o._breaks(o.GRID, (0, 2), (6, 0))), [Q(1, 4)])

    def test_constant_belief(self):
        self.assertEqual(list(o._breaks(o.GRID, (1, 1), (2, 2))), [])

    def test_both_endpoints_positive(self):
        nodes = list(zip(o.GRID, (1, -1, 1), strict=True))
        self.assertEqual(
            o._positive(nodes),
            [o._interval(0, "1/4", True, False), o._interval("3/4", 1, False, True)],
        )

    def test_flat_zero(self):
        self.assertEqual(o._positive([(Q(0), 0), (Q(1), 0)]), [])

    def test_singleton_tie(self):
        rows = {q: {0: Q(0), 7: abs(q - Q(1, 2)), 8: abs(q - Q(1, 2))} for q in o.GRID}
        policy = o._envelope(o.GRID, rows)
        self.assertEqual([row["action"] for row in policy], [7, 0, 7])
        self.assertEqual(
            policy[1], {"action": 0, **o._interval("1/2", "1/2", True, True)}
        )

    def test_cost_and_decision(self):
        fresh = [(2, 2), (0, 2), (2, 0), (1, 1), (1, 1)]
        linked = [(2, 2), (2, 0), (0, 2), (1, 1), (1, 1)]
        row = o.profile(SimpleBook(), fresh, linked, 1)
        self.assertEqual(row["actions"], {"0": 7, "1/2": 0, "1": 7})
        self.assertEqual(
            row["7"]["strict"],
            [
                o._interval(0, "63/128", True, False),
                o._interval("65/128", 1, False, True),
            ],
        )
        self.assertEqual(row["8"]["strict"], [])
        self.assertEqual(row["7"]["gain_mu"]["1/2"], -7812.5)
