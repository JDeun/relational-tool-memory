import base64
import unittest

from rtm_lib_recount import recount, verify


def _pack(items):
    values = b"".join(x.to_bytes(2, "little") for x in items)
    return base64.b64encode(values).decode("ascii")


def _event(pos, main, other):
    return {
        "n": max(1, len(pos)),
        "pos": pos,
        "ranks": {"inside": _pack(main), "direct": _pack(other)},
    }


def _data(cohort="A", eligible=18):
    projects = []
    for i in range(24):
        events = []
        if i < eligible:
            events = [
                _event([0, 2], [256, 255, 256], [2, 3, 1]),
                _event([], [], []),
                _event([1], [4, 4, 1], [1, 5, 3]),
            ]
        projects.append(
            {
                "ticks": 5,
                "alerts": {"inside": 1, "direct": 0},
                "false": {"inside": 1, "direct": 0},
                "events": events,
            }
        )
    return {
        "cohort": cohort,
        "methods": ["inside", "direct"],
        "controls": ["direct"],
        "projects": projects,
    }


class RankRecount(unittest.TestCase):
    def test_positive_filter_ties_and_oov(self):
        out = recount(_data())
        first = out["methods"]["inside"]
        self.assertEqual((first["first"], first["second"], first["both"]), (18, 0, 0))
        self.assertEqual(first["hit1"], 18)
        self.assertEqual(first["hit5"], 36)
        self.assertAlmostEqual(first["mrr"], 5 / 9)
        self.assertAlmostEqual(first["known_mrr"], 5 / 6)
        self.assertEqual(first["false"], 24)
        self.assertEqual(out["comparisons"]["direct"]["first"]["leave_min"], 17)
        # Every one of the 18 paired projects loses. Removing any one leaves 17.
        self.assertEqual(out["comparisons"]["direct"]["second"]["gap"], -18)
        self.assertEqual(out["comparisons"]["direct"]["second"]["leave_min"], -17)
        self.assertFalse(out["pass"])

    def test_macro_and_no_second_event(self):
        raw = _data()
        raw["projects"][-1]["events"] = [_event([1], [0, 1], [1, 0])]
        out = recount(raw)
        self.assertEqual(out["pairs"], 18)
        self.assertAlmostEqual(out["methods"]["inside"]["macro"], 11 / 19)
        self.assertAlmostEqual(out["methods"]["inside"]["mrr"], 31 / 55)

    def test_leave_project_breaks_gate(self):
        raw = _data()
        for i, p in enumerate(raw["projects"][:18]):
            p["events"][-1] = _event([1], [0, 1], [1, 0])
            if i:
                p["events"][0] = _event([1], [0, 1], [0, 1])
        out = recount(raw)
        self.assertEqual(out["comparisons"]["direct"]["first"]["gap"], 1)
        self.assertEqual(out["comparisons"]["direct"]["first"]["leave_min"], 0)
        self.assertFalse(out["pass"])

    def test_reject_bad_candidates(self):
        for bad in ([0, 0], [3], [-1]):
            raw = _data()
            raw["projects"][0]["events"][0]["pos"] = bad
            with self.assertRaises(ValueError):
                recount(raw)

    def test_recovers_two_cohorts_and_catches_tampering(self):
        a, b = _data(), _data("B", 15)
        reports = [recount(a), recount(b)]
        reports[0]["extra"] = 42
        self.assertEqual(verify(a, b, reports)["checked_scores"], 70)
        reports[1]["methods"]["inside"]["macro"] += 1e-8
        with self.assertRaises(ValueError):
            verify(a, b, reports)
