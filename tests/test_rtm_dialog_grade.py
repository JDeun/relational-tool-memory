import unittest

import rtm_dialog_grade as grader


def fixture():
    # Identical diagnostic replies. The first target is shared by both worlds.
    panel = {
        "labels": [["a", "x"], ["a", "y"]],
        "weights": [[3, 1], [1, 3]],
        "first": [["", ""]],
        "second": [[["", ""]]],
    }
    rows, metrics = {}, {}
    for key in grader.METHODS:
        constant = key == "uniform"
        rows[key] = [[0, 0, 3, 0 if constant else i // 2] for i in range(4)]
        metrics[key] = {
            "first": 8,
            "second": 4 if constant else 6,
            "both": 4 if constant else 6,
            "rejected": 0,
            "fixed": int(constant),
            "lost": 3 * int(constant),
        }
    return panel, {"rows": rows, "metrics": metrics, "repairs": {}, "checks": []}


class DialogGradeTests(unittest.TestCase):
    def test_weighting_and_reversal(self):
        result = grader.grade(*fixture())
        self.assertEqual(result["mass"], 8)
        self.assertEqual(result["split_mass"], {"stay": 6, "change": 2})
        model = result["methods"]["q06"]
        self.assertEqual((model["stay"], model["change"]), (6, 0))
        self.assertEqual(model["unweighted"], {"first": 4, "second": 2, "both": 2})
        self.assertEqual(model["vs_uniform"]["both"], {"gain": 3, "loss": 1})
        self.assertEqual(result["methods"]["uniform"]["change"], 1)
        self.assertEqual(
            result["comparisons"]["q06"]["uniform"]["both"], {"gap": 2, "leave_min": 0}
        )
        self.assertEqual(result["pass"], {"q06": False, "q17": False})
        self.assertEqual(len(result["comparisons"]["q17"]), 12)

    def test_leave_entire_old_world_out(self):
        self.assertEqual(
            grader._contrast([1, 4, 2], [2, 1, 2]), {"gap": 2, "leave_min": -1}
        )

    def test_tampered_scores(self):
        panel, trial = fixture()
        trial["metrics"]["q17"]["both"] = 8
        with self.assertRaises(ValueError):
            grader.grade(panel, trial)

    def test_fixed_menu_cannot_branch(self):
        panel, trial = fixture()
        panel["first"][0][0] = "distinct"
        panel["second"][0].append(["", ""])
        # Preserve the indistinguishable leaf in every method by giving them a
        # second first-action option. Only q06_fixed uses distinct first replies.
        panel["first"].append(["", ""])
        panel["second"].append([["", ""], ["", ""]])
        for key, rows in trial["rows"].items():
            for i, row in enumerate(rows):
                if key == "q06_fixed":
                    row[1:] = [i % 2, 1 << (i % 2), i % 2]
                else:
                    row[0] = 1
        for name in ("q06_fixed", "oracle", "fixed"):
            trial["metrics"][name].update(second=8, both=8, rejected=2, fixed=2)
        for name in ("fixed", "oracle"):
            trial["rows"][name] = [[0, 0, 1 << (i % 2), i % 2] for i in range(4)]
        with self.assertRaisesRegex(ValueError, "fixed policy"):
            grader.grade(panel, trial)
