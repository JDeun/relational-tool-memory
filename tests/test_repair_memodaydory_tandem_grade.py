"""TANDEM. Hand checks on tiny metric helpers. No panel generation."""

import unittest

import rtm_repair_memodaydory_tandem_grade as grade


class TandemGradeTest(unittest.TestCase):
    def test_role_and_final_instruction(self):
        self.assertEqual(grade._history(1, 0, 0, 1, 0), 0)
        self.assertEqual(grade._history(1, 0, 0, 0, 0), 1)
        self.assertEqual(grade._history(1, 0, 1, 0, 0), 0)
        self.assertEqual(grade._history(1, 0, 2, 0, 1), 1)
        self.assertEqual(grade._history(1, 0, 3, 1, 1), 0)

    def test_conditional_request(self):
        # Use the second signal only after the first signal is one.
        p = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1]
        self.assertEqual(grade._read(p, [0, 1]), (0, 1, 0, 1))
        self.assertEqual(grade._read(p, [1, 0]), (1, 0, 0, 2))
        self.assertEqual(grade._read(p, [1, 1]), (1, 1, 1, 2))
        p[10] = 1
        with self.assertRaises(ValueError):
            grade._read(p, [1, 0])

    def test_skipped_observations(self):
        p = [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
        self.assertEqual(grade._read(p, [1, 1]), (0, 1, 0, 0))
        p[9] = 1
        with self.assertRaises(ValueError):
            grade._read(p, [1, 1])

    def test_fixed_inversion_without_reading(self):
        p = [0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1]
        for z in ([0, 0], [0, 1], [1, 0], [1, 1]):
            self.assertEqual(grade._read(p, z)[2:], (1, 0))
        p[12] = 0
        with self.assertRaises(ValueError):
            grade._read(p, [0, 0])

    def test_stage_truth_and_shared_cost(self):
        c = grade.Case(0, 0, 0, 1, 0, 1, 1, 2)
        self.assertEqual(grade._judge(c, 0), (True, False, False, True, True))
        layout = grade.Layout([c, c], {}, {"pair": [0, 1]}, {}, {})
        cost = grade._cost(layout)
        self.assertEqual(cost["requests"]["after"], 4)
        self.assertEqual(cost["shared"]["after"], 2)
        self.assertEqual(cost["shared"]["rechecks"], 1)

    def test_shared_depth_is_maximum_in_either_order(self):
        second = grade.Case(0, 0, 1, 0, 0, 1, 1, 2)
        first = grade.Case(1, 0, 1, 0, 0, 1, 0, 1)
        skip = grade.Case(2, 0, 1, 0, 0, 1, 1, 0)
        layout = grade.Layout(
            [first, second, first, skip], {}, {"a": [0, 1], "b": [2, 3]}, {}, {}
        )
        cost = grade._cost(layout)
        self.assertEqual(cost["requests"]["after"], 4)
        self.assertEqual(cost["shared"]["after"], 3)
        self.assertEqual(cost["shared"]["asks"], 2)
        self.assertEqual(cost["shared"]["rechecks"], 1)
        scores = grade._utility(
            {k: 3 for k in grade.STAGES}, {k: 1 for k in grade.STAGES}, cost
        )
        self.assertEqual(scores["requests"]["after"], 188)
        self.assertEqual(scores["shared"]["after"], 189)
        self.assertEqual(scores["pairs"]["after"], 61)

    def test_mode_order_and_wrong_flip(self):
        # Mode order is B, A. Both are wrong despite changing at the right time.
        b = grade.Case(0, 0, 0, 1, 0, 0, 0, 0)
        a = grade.Case(0, 1, 1, 1, 0, 0, 0, 0)
        layout = grade.Layout([b, a], {}, {}, {0: {0: 1, 1: 0}}, {})
        cell = grade._paired(layout, [1, 0])["flip"]
        self.assertEqual(
            (cell["matched"], cell["bothCorrect"], cell["bothWrong"]), (1, 0, 1)
        )
        self.assertEqual((cell["fixedForB"], cell["lostForB"]), (0, 1))

    def test_leave_a_whole_tool(self):
        d = grade._compare(
            [1, 1, 0, 1],
            [0, 0, 1, 1],
            {0: [0], 1: [1], 2: [2, 3]},
            {"tool": {"A": [0, 1], "B": [2, 3]}},
        )
        self.assertEqual((d["fixed"], d["lost"], d["net"]), (2, 1, 1))
        self.assertEqual((d["leaveMin"], d["leaveToolMin"]), (0, -1))

    def test_fixed_boolean_schema(self):
        cell = {
            "matched": 1,
            "pairs": 1,
            "bothCorrect": 0,
            "fixedForB": 0,
            "lostForB": 1,
        }
        delta = {"fixed": 0, "lost": 0, "net": 0}
        tied = {
            "history": 1,
            "pre": 1,
            "after": 1,
            "pairs": 0,
            "flipPairs": 0,
            "holdPairs": 0,
            "mode": {"flip": cell, "hold": cell},
            "probeChange": {k: delta for k in grade.CONTROLS},
        }
        groups = {group: {"0": delta} for group in grade.GROUPS}
        groups["change"] = {"flip": delta, "hold": delta}
        vs = {"groups": groups, "leaveMin": 0, "leaveToolMin": 0}
        summary = {
            "arms": {k: tied for k in grade.ARMS},
            "vs": {k: {s: vs for s in grade.STAGES} for k in grade.ARMS[1:]},
            "cost": {
                "requests": {
                    "first": 2,
                    "always": 4,
                    "after": 1,
                    "asks": 1,
                    "rechecks": 0,
                }
            },
        }
        summary["cost"]["shared"] = {
            "pre": 0,
            "first": 1,
            "always": 2,
            "after": 1,
            "asks": 1,
            "rechecks": 0,
        }
        summary["cost"]["requests"]["pre"] = 0
        tied["cost"] = summary["cost"]
        tied["utility64"] = grade._utility(
            {k: 1 for k in grade.STAGES}, {k: 0 for k in grade.STAGES}, summary["cost"]
        )
        flags = grade.flags(summary)
        self.assertEqual(len(flags), 202)
        self.assertNotIn("afterBetter_independent", flags)
        self.assertFalse(flags["policyUtilityBetter_robust"])
        self.assertFalse(flags["policySharedUtilityBetter_driftOnly"])
        self.assertTrue(flags["probeUtilityBetter_first"])
        self.assertFalse(flags["probePairUtilityBetter_first"])
        self.assertTrue(all(type(x) is bool for x in flags.values()))
        self.assertTrue(flags["modeFlipAll"])
        self.assertFalse(flags["modeFlipBothAll"])
        self.assertFalse(flags["mainPass"])
        summary["arms"]["internal"] = {**tied, "after": 2}
        changed = grade.flags(summary)
        self.assertEqual(flags.keys(), changed.keys())
        self.assertTrue(changed["afterAll"])
        self.assertFalse(changed["mainPass"])
        # Better policy controls have no vote in architectural superiority.
        summary["arms"]["internal"] = {
            **tied,
            "after": 2,
            "pairs": 1,
            "flipPairs": 1,
            "holdPairs": 1,
        }
        for name in grade.ARCHITECTURES:
            summary["vs"][name]["after"] = {**vs, "leaveMin": 1, "leaveToolMin": 1}
        for name in grade.POLICIES:
            summary["arms"][name] = {**tied, "after": 3}
        final = grade.flags(summary)
        self.assertTrue(final["mainPass"])
        self.assertFalse(final["policyAfterBetter_independent"])
