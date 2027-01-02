"""MIZZEN. Hand calculations only, no device rows or scoring data."""

import unittest

import rtm_repair_memodaydory_mizzen_grade as grade


class MizzenGradeTest(unittest.TestCase):
    def test_probe_only_used_on_request(self):
        c = grade.Case(0, 0, 0, 1, 0, 1)
        self.assertEqual(grade._judge(c, 1, 0), (True, False, False))
        self.assertEqual(grade._judge(c, 1, 1), (True, False, True))
        self.assertEqual(grade._judge(c, 0, 1), (False, True, False))

    def test_leave_out_all_requests_and_translations(self):
        d = grade._compare(
            [True, True, False, True],
            [False, False, True, True],
            {"first": [0, 1], "second": [2, 3]},
            {"ko": {"1": [0, 2]}},
        )
        self.assertEqual(
            (d["fixed"], d["lost"], d["net"], d["leaveMin"]), (2, 1, 1, -1)
        )
        self.assertEqual(d["groups"]["ko"]["1"], {"fixed": 1, "lost": 1, "net": 0})

    def test_command_edges(self):
        # Noncanonical order 10, 11, 00, 01. A alone determines the target.
        cases = [
            grade.Case(0, 0, 2, 1, 0, 0),
            grade.Case(1, 0, 3, 1, 1, 0),
            grade.Case(2, 0, 0, 0, 0, 0),
            grade.Case(3, 0, 1, 0, 0, 0),
        ]
        quartets = {0: {0: 2, 1: 3, 2: 0, 3: 1}}
        good = grade._quartets(cases, [1, 1, 0, 0], quartets)
        self.assertEqual(good["quartets"], 1)
        bad = grade._quartets(cases, [0, 0, 0, 0], quartets)
        self.assertEqual((bad["constant"], bad["quartets"]), (1, 0))
        self.assertEqual(bad["transitions"]["A"]["flip"]["matched"], 0)
        self.assertEqual(
            bad["transitions"]["B"]["hold"],
            {"pairs": 2, "bothCorrect": 1, "matched": 2},
        )

    def test_or_revision_uses_history(self):
        cases = [grade.Case(0, 0, 3, 1, 0, 1), grade.Case(1, 0, 2, 1, 1, 0)]
        pred = {"prior": [[0], [1]], "bits": [[1], [1]], "ask": [[1], [0]]}
        result = grade._revision(cases, pred)
        self.assertEqual(result["eleven"]["history"]["net"], 1)
        self.assertEqual(result["eleven"]["pre"]["net"], -1)
        self.assertEqual(result["eleven"]["after"]["net"], 1)
        self.assertEqual(result["other"]["history"]["changed"], 0)

    def test_public_checks_have_fixed_shape(self):
        tied = {
            "history": 1,
            "pre": 1,
            "after": 1,
            "pairs": 1,
            "quartets": 1,
            "constant": 0,
            "or": {
                "eleven": {"history": {"net": 1}},
                "other": {"history": {"changed": 0}},
            },
        }
        summary = {
            "arms": dict.fromkeys(grade.ARMS, tied),
            "vs": {key: {"after": {"leaveMin": 0}} for key in grade.ARMS[1:]},
        }
        flags = grade.flags(summary)
        self.assertTrue(all(type(v) is bool for v in flags.values()))
        self.assertLessEqual(len(flags), 130)
        self.assertFalse(flags["mainPass"])
        self.assertTrue(flags["orElevenImproved"])
        self.assertTrue(flags["orOtherStable"])
        summary["arms"]["internal"] = {**tied, "after": 2}
        new = grade.flags(summary)
        self.assertEqual(new.keys(), flags.keys())
        self.assertTrue(new["afterAll"])
        self.assertFalse(new["mainPass"])
