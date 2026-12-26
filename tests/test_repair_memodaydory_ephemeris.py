"""Hand checks for EPHEMERIS on small synthetic laws and lines."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_ephemeris as ep


class EphemerisTests(unittest.TestCase):
    def test_polarity_and_shared_tool(self):
        # Only extremes, H=0 with probability 3/4, no event noise.
        masses = ep.law(Q(0), Q(1), -1)
        self.assertEqual(masses[0, 0, 0, 0], Q(3, 4) * Q(49 + 1, 128))
        self.assertTrue(all(e == f ^ z for (_, e, f, z), m in masses.items() if m))

        # Half the mass at the center gives P(H=1)=3/8 at t=1.
        masses = ep.law(Q(1, 4), Q(1, 2), 1)
        self.assertEqual(sum(m for (_, e, _, _), m in masses.items() if e), Q(7, 16))
        self.assertEqual(
            sum(m for (_, e, f, z), m in masses.items() if e != f ^ z), Q(3, 8)
        )

    def test_joint_value_cost_and_ties(self):
        laws = [{(1, 0, 1, 0): Q(1)}, {(0, 1, 0, 1): Q(1)}]
        lines = ep.policies("joint", laws)
        self.assertEqual(len(lines), 36)
        self.assertEqual(lines["stop 00"], (Q(1, 4), 0))
        self.assertEqual(lines["stop 01"], (Q(1, 2), Q(1, 2)))
        self.assertEqual(lines["Z 01/10"], (Q(127, 128), 0))
        self.assertEqual(ep.choose(lines, 0), "Z 01/10")
        self.assertEqual(ep.choose(lines, Q(63, 64)), "stop 01")
        self.assertEqual(ep.compare(lines, lines)["loss_intervals"], [])

    def test_binary_targets_and_answer_orientation(self):
        laws = [{(1, 0, 1, 0): Q(1)}, {(0, 1, 0, 1): Q(1)}]
        for kind, answers in (("F", "0/1"), ("Z", "1/0")):
            lines = ep.policies(kind, laws)
            self.assertEqual(len(lines), 10)
            self.assertEqual(ep.choose(lines, 0), "Z " + answers)
            self.assertEqual(lines["Z " + answers], (Q(127, 128), 0))

    def test_open_interval_and_supremum(self):
        default = {"stop": (Q(1, 2), Q(0)), "Z": (Q(1, 2), Q(1, 2))}
        actual = {**default, "Z": (Q(1, 4), Q(1, 2))}
        row = ep.compare(actual, default)
        self.assertEqual(row["loss_length"], Q(1, 2))
        self.assertEqual(
            row["loss_intervals"],
            [{"lo": 0, "hi": Q(1, 2), "include_lo": False, "include_hi": False}],
        )
        self.assertEqual(row["loss_supremum"], Q(1, 4))
        self.assertFalse(row["loss_attained"])
        self.assertIsNone(row["max_loss"])
        self.assertEqual(row["witness"]["side"], "from_right")

    def test_isolated_loss_at_a_three_way_tie(self):
        default = {
            "stop": (Q(1, 2), Q(0)),
            "Z": (Q(1, 2), Q(-1, 4)),
            "E": (Q(1, 2), Q(1, 4)),
        }
        actual = {**default, "stop": (Q(1, 4), Q(0))}
        row = ep.compare(actual, default)
        self.assertEqual(row["loss_length"], 0)
        self.assertEqual(
            row["loss_intervals"],
            [{"lo": 0, "hi": 0, "include_lo": True, "include_hi": True}],
        )
        self.assertEqual(row["max_loss"], Q(1, 4))
        self.assertTrue(row["loss_attained"])
        self.assertEqual(row["witness"]["t"], 0)
