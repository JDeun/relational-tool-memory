"""PINTLE hand checks on individual metrics, without a device panel."""

import unittest

import rtm_repair_memodaydory_pintle_grade as grade


class PintleGradeTest(unittest.TestCase):
    def test_forcing_is_last_before_sign(self):
        self.assertEqual(grade._history(1, 1, 0, 1, 0), 0)
        self.assertEqual(grade._history(1, 1, 1, 1, 0), 1)
        self.assertEqual(grade._history(1, 1, 0, 0, 0), 1)
        self.assertEqual(grade._history(1, 1, 2, 1, 0), 0)
        self.assertEqual(grade._history(0, 1, 3, 1, 1), 0)

    def test_signal_requires_request(self):
        c = grade.Case(0, 0, 1, 0, 1)
        self.assertEqual(grade._judge(c, 1, 0), (True, False, False))
        self.assertEqual(grade._judge(c, 1, 1), (True, False, True))
        self.assertEqual(grade._judge(c, 0, 1), (False, True, False))

    def test_leave_whole_tool(self):
        situations = {0: [0, 1], 1: [2, 3], 2: [4, 5]}
        groups = {"tool": {"0": [0, 1, 2, 3], "1": [4, 5]}}
        d = grade._compare([1, 1, 1, 1, 0, 0], [0, 1, 0, 0, 1, 0], situations, groups)
        self.assertEqual((d["fixed"], d["lost"], d["net"]), (3, 1, 2))
        self.assertEqual((d["leaveMin"], d["leaveToolMin"]), (0, -1))
        self.assertEqual(d["groups"]["tool"]["0"]["net"], 3)

    def test_ordinary_and_force_constants(self):
        cases = [grade.Case(i, 0, y, y, 0) for i, y in enumerate([0, 1, 1, 1])]
        body = {(0, 0, 0, 0, 0): [0, 1], (0, 0, 0, 3, 0): [2, 3]}
        layout = grade.Layout(cases, {}, {}, body, {}, {}, {})
        flat = grade._paired(layout, [0, 0, 0, 0])
        self.assertEqual((flat["falseConstants"], flat["wrongConstants"]), (1, 1))
        self.assertEqual(flat["body"]["force"]["matched"], 1)
        self.assertEqual(flat["forcePairs"], 0)
        good = grade._paired(layout, [0, 1, 1, 1])
        self.assertEqual((good["ordinaryPairs"], good["forcePairs"]), (1, 1))

    def test_matching_transitions_can_be_wrong(self):
        cases = [
            grade.Case(0, 0, 0, 0, 0),
            grade.Case(0, 1, 1, 1, 0),
            grade.Case(1, 0, 0, 0, 0),
            grade.Case(1, 1, 0, 0, 0),
        ]
        modes = {(0, 0, 1, 0, 0): [0, 1], (0, 0, 1, 2, 0): [2, 3]}
        layout = grade.Layout(cases, {}, {}, {}, modes, {}, {})
        cells = grade._paired(layout, [1, 0, 1, 1])["mode"]
        for key in ("flip", "hold", "activeHold"):
            self.assertEqual(
                cells[key], {"pairs": 1, "matched": 1, "bothCorrect": 0, "bothWrong": 1}
            )

    def test_only_fixed_hypotheses(self):
        cell = {"pairs": 1, "matched": 1, "bothCorrect": 0}
        tied = {
            "history": 1,
            "pre": 1,
            "after": 1,
            "pairs": 1,
            "ordinaryPairs": 1,
            "forcePairs": 1,
            "body": {"force": cell},
            "mode": {k: cell for k in ("flip", "hold", "activeHold", "inactiveHold")},
            "falseConstants": 0,
            "wrongConstants": 1,
        }
        delta = {
            "leaveMin": 0,
            "leaveToolMin": 0,
            "groups": {k: {"1": {"net": 0}} for k in grade.GROUPS},
        }
        summary = {
            "arms": {arm: tied for arm in grade.ARMS},
            "vs": {arm: {k: delta for k in grade.STAGES} for arm in grade.ARMS[1:]},
        }
        flags = grade.flags(summary)
        self.assertTrue(all(type(v) is bool for v in flags.values()))
        self.assertEqual(len(flags), 157)
        self.assertFalse(flags["mainPass"])
        self.assertTrue(flags["modeFlipAll"])
        self.assertFalse(flags["modeFlipBothAll"])
        summary["arms"]["internal"] = {**tied, "after": 2}
        summary["arms"]["select"] = {**tied, "after": 2}
        new = grade.flags(summary)
        self.assertEqual(new.keys(), flags.keys())
        self.assertTrue(new["afterBetter_deep"])
        self.assertFalse(new["afterAll"])
        self.assertTrue(new["selectAfterBoth"])
