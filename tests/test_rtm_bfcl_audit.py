import unittest

from rtm_bfcl_audit import answers, decisions, margins, replay, tally, verdict


def entry(order, scores):
    return {
        "order": order,
        "scores": dict.fromkeys(
            (
                "base",
                "copy",
                "middle",
                "aligned",
                "slot",
                "swap",
                "bm25",
                "field",
                "char",
                "vote",
            ),
            scores,
        ),
    }


class IndependentAuditTest(unittest.TestCase):
    def test_answers_join(self):
        q = [
            {"id": key, "function": [{"name": "sky"}, {"name": "sea"}]}
            for key in ("a", "b")
        ]
        g = [
            {"id": "b", "ground_truth": [{"sky": {}}]},
            {"id": "a", "ground_truth": [{"sea": {}}]},
        ]
        self.assertEqual(answers(q, g), [1, 0])
        for wrong in (g[:1], [g[0]] * 2, g + g):
            with self.assertRaises(ValueError):
                answers(q, wrong)

    def test_align_and_tie(self):
        a = entry([2, 0, 1], [4, 0, 2])
        b = entry([0, 1, 2], [2, 3, 1])
        res = decisions(a, b, "base", 2)
        self.assertTrue(res["first"] and res["mean"] and res["mean_tie"])
        self.assertFalse(res["second"] or res["same_candidate"] or res["same_slot"])

    def test_leave_out(self):
        groups = [{0, 1}, {2}, {3}]
        d = margins({0, 1, 3}, {2, 3}, groups)
        self.assertEqual(
            (d["gap"], d["leave_group_min"], d["leave_group_max"]), (1, -1, 2)
        )
        self.assertIsNone(margins({2}, set(), [{2}])["leave_group_min"])
        parts = {"all": set(range(4)), "large": {0, 1}, "rest": {2, 3}}

        def col(ids):
            return {"both": ids, "mean": ids}

        h = {"x_aligned": col({0, 2, 3}), "x_base": col({1}), "x_slot": col({1})}
        fail = verdict(h, parts, groups, "x")
        self.assertIn(["large", "slot", "both"], fail)
        h["x_aligned"] = col({0, 1, 2, 3})
        self.assertEqual(verdict(h, parts, groups, "x"), [])

    def test_fields_and_group_tie(self):
        a = entry([1, 0], [0.5, 0.5])
        b = entry([0, 1], [0.5, 0.5])
        c = entry([1, 0], [0, 1])
        p = {(0, "full"): a, (0, "rotated"): b}
        extra = {(0, "anonymous"): c, (0, "name"): a, (0, "noargs"): c}
        paths = {
            "lexical": {**p, **extra},
            "q06-fields": extra,
            "q06-pair": p,
            "q17-pair": p,
        }
        h, f = replay(paths, [1])
        result = tally(h, f, {0}, [{0}])
        self.assertEqual(result["fields"]["06_base"]["full_only_against_anonymous"], 1)
        self.assertEqual(result["scores"]["17_external"]["mean"], 1)
        self.assertEqual(result["scores"]["bm25"]["both"], 0)
