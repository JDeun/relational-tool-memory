"""Synthetic requests and hand-counted outcomes for the independent switch check."""

import unittest
from itertools import product

from research.evaluations.rtm_switch_check import _passes, verify

_ANSWERS = ([0, 3], [3, 0], [1, 2], [2, 1])


def _trial(tag):
    panels = {}
    for name in ("A", "B"):
        rows = []
        for g, s, a, k in product(
            range(4), range(4), range(2), ("same", "cross", "placebo")
        ):
            desired = s if k == "placebo" else s ^ (2, 1)[a]
            donor = s ^ (1, 2)[a] if k == "placebo" else 3 - s
            pred = {
                m: list(_ANSWERS[s])
                for m in ("base", "random", "late", "pre", "erase", "reverse")
            }
            for method in ("natural", "swap", "direct", "external"):
                pred[method] = list(_ANSWERS[desired])
            pred["full"] = list(_ANSWERS[donor])
            rows.append({"state": s, "group": g, "axis": a, "kind": k, "pred": pred})
        panels[name] = {"rows": rows}
    return {"panels": panels, "tag": tag}


def _summary_panel():
    result = {}
    for kind in ("same", "cross", "placebo"):
        placebo = kind == "placebo"
        methods = {}
        for m in (
            "base",
            "full",
            "natural",
            "swap",
            "direct",
            "external",
            "erase",
            "late",
            "pre",
            "random",
            "reverse",
        ):
            hit = m in ("natural", "swap", "direct", "external") or (
                placebo and m != "full"
            )
            n = 32 if hit else 0
            methods[m] = {
                "first": n,
                "second": n,
                "both": n,
                "p": n // 2,
                "r": n // 2,
                "retained": 0 if m == "full" else 32,
            }
        comparisons = {}
        for name in ("base", "full", "random", "late", "pre"):
            gap = 0 if placebo and name != "full" else 8
            comparisons[name] = {
                "groups": [gap] * 4,
                "gap": 4 * gap,
                "leave_min": 3 * gap,
            }
        row = {"n": 32, "methods": methods, "comparisons": comparisons}
        if placebo:
            row["same_as_base"] = 32
        else:
            row.update(eligible=32, eligible_swap=32)
        result[kind] = row
    return result


def _sample():
    return (
        _trial("06"),
        _trial("17"),
        {tag: {name: _summary_panel() for name in ("A", "B")} for tag in ("06", "17")},
    )


class SwitchCheckTests(unittest.TestCase):
    def test_perfect(self):
        result = verify(*_sample())
        self.assertEqual(result["rows"], 384)
        self.assertEqual(result["direct_correct"], 384)
        self.assertEqual(result["external_equal"], 384)
        self.assertEqual(result["predictions"], 4224)
        for model in ("06", "17"):
            self.assertEqual(
                result["gate"][model], {"A": True, "B": True, "both": True}
            )

    def test_boundary_values(self):
        scores = _summary_panel()
        scores["same"]["methods"]["swap"].update(both=24, p=10, r=14, retained=28)
        scores["placebo"]["same_as_base"] = 28
        self.assertTrue(_passes(scores))
        scores["placebo"]["same_as_base"] = 27
        self.assertFalse(_passes(scores))

    def test_one_panel_condition_fails(self):
        for field, value in (("both", 23), ("p", 9), ("r", 9), ("retained", 27)):
            scores = _summary_panel()
            scores["cross"]["methods"]["swap"][field] = value
            self.assertFalse(_passes(scores))
        for control in ("base", "full", "random"):
            scores = _summary_panel()
            scores["same"]["comparisons"][control]["leave_min"] = 0
            self.assertFalse(_passes(scores))

    def test_ordinary_consistency(self):
        for method in ("base", "natural", "full", "direct", "external"):
            left, right, summary = _sample()
            pred = right["panels"]["B"]["rows"][0]["pred"]
            pred[method][0] ^= 1
            with self.assertRaisesRegex(ValueError, method):
                verify(left, right, summary)

    def test_group_gaps_and_conditional_counts(self):
        for key in ("groups", "leave_min", "eligible_swap", "eligible"):
            left, right, summary = _sample()
            row = summary["06"]["A"]["cross"]
            if key == "groups":
                row["comparisons"]["late"][key] = [7, 9, 8, 8]
            elif key == "leave_min":
                row["comparisons"]["pre"][key] = 23
            else:
                row[key] -= 1
            with self.assertRaisesRegex(ValueError, key):
                verify(left, right, summary)

    def test_repeated_and_malformed(self):
        for invalid in (True, -1, 4, 2.0):
            left, right, summary = _sample()
            rows = left["panels"]["A"]["rows"]
            rows[0]["pred"]["random"][0] = invalid
            with self.assertRaises(ValueError):
                verify(left, right, summary)
        left, right, summary = _sample()
        rows = left["panels"]["B"]["rows"]
        rows[-1] = rows[0]
        with self.assertRaisesRegex(ValueError, "repeated"):
            verify(left, right, summary)
