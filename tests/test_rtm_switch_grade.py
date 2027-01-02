import unittest
from itertools import product

import rtm_switch_grade as scorer


def fixture():
    answers = [["20", "80"], ["30", "90"], ["21", "79"], ["19", "81"]]
    choices = [["19", "20", "21", "30"], ["79", "80", "81", "90"]]
    group = {
        "inputs": ["a", "b", "c", "d"],
        "observed": answers,
        "choices": choices,
        "answers": answers,
        "edits": [[answers[s ^ 2], answers[s ^ 1]] for s in range(4)],
    }

    def encode(state):
        return [choices[i].index(value) for i, value in enumerate(answers[state])]

    rows = []
    for g, state, axis, k in product(range(4), range(4), range(2), scorer.KINDS):
        target = state if k == "placebo" else state ^ (2 if axis == 0 else 1)
        pred = {name: encode(target) for name in scorer.METHODS}
        pred["base"] = encode(state)
        if g == 0 and k == "cross":
            pred["swap"] = encode(state)
            pred["external"] = encode(state)
        rows.append({"group": g, "state": state, "axis": axis, "kind": k, "pred": pred})
    return [group] * 4, {"checks": {"ok": True}, "rows": rows}


class SwitchGradeTests(unittest.TestCase):
    def test_order_and_group_omission(self):
        g, p = fixture()
        p["rows"].reverse()
        result = scorer.grade(g, p)
        cross = result["cross"]
        self.assertEqual(
            cross["methods"]["swap"],
            {"first": 24, "second": 24, "both": 24, "p": 12, "r": 12, "retained": 32},
        )
        self.assertEqual(
            cross["comparisons"]["base"],
            {"gap": 24, "groups": [0, 8, 8, 8], "leave_min": 16},
        )
        self.assertEqual(cross["comparisons"]["full"]["leave_min"], -8)
        self.assertEqual((cross["eligible"], cross["eligible_swap"]), (32, 24))
        self.assertEqual(result["placebo"]["same_as_base"], 32)
        self.assertEqual(result["checks"], p["checks"])

    def test_nontarget_property_of_both_answers(self):
        g, p = fixture()
        row = p["rows"][0]
        # Precision is edited. One wrong rounding prediction breaks preservation.
        row["pred"]["random"][0] = g[0]["choices"][0].index(g[0]["answers"][3][0])
        row["pred"]["natural"][1] = g[0]["choices"][1].index(g[0]["answers"][0][1])
        same = scorer.grade(g, p)["same"]
        self.assertEqual(same["eligible"], 31)
        self.assertEqual(same["methods"]["random"]["retained"], 31)
        self.assertEqual(same["methods"]["natural"]["retained"], 32)
        self.assertEqual(same["methods"]["random"]["second"], 32)
        self.assertEqual(same["methods"]["random"]["first"], 31)

    def test_unique_complete(self):
        g, p = fixture()
        p["rows"].pop()
        with self.assertRaises(ValueError):
            scorer.grade(g, p)
        p["rows"].append(p["rows"][0])
        with self.assertRaises(ValueError):
            scorer.grade(g, p)

    def test_corrupted_controls(self):
        for key in ("external", "direct", "natural", "swap"):
            g, p = fixture()
            pred = p["rows"][0]["pred"]
            if key == "swap":
                pred.pop(key)
            elif key == "natural":
                pred[key] = [False, 0]
            else:
                pred[key] = pred["base"]
            with self.assertRaises(ValueError):
                scorer.grade(g, p)
