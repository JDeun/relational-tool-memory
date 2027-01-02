import unittest
from copy import deepcopy

from rtm_dialog_recount import verify


def _example():
    panel = {
        "first": [["a", "a", "b", "b"]],
        "second": [[["x", "y", "x", "x"], ["x", "x", "x", "y"]]],
        "labels": [["0", "0"], ["1", "0"], ["0", "1"], ["1", "1"]],
        "weights": [[2, 2, 1, 1], [2, 2, 1, 1], [1, 1, 2, 2], [1, 1, 2, 2]],
    }
    left = [[0, 0, 1, 0], [0, 0, 2, 1], [0, 0, 12, 2], [0, 0, 12, 2]]
    right = [[0, 1, 3, 0], [0, 1, 3, 0], [0, 1, 4, 2], [0, 1, 8, 3]]
    tree = left[:2] + right[2:]
    rows = {
        key: [row.copy() for row in values]
        for key, values in {
            "oracle": tree * 4,
            "fixed": left * 2 + right * 2,
            "other": right * 2 + left * 2,
        }.items()
    }
    metrics = {
        "oracle": {
            "first": 24,
            "second": 24,
            "both": 24,
            "rejected": 16,
            "fixed": 16,
            "lost": 0,
        },
        "fixed": {
            "first": 20,
            "second": 24,
            "both": 20,
            "rejected": 16,
            "fixed": 12,
            "lost": 0,
        },
        "other": {
            "first": 16,
            "second": 24,
            "both": 16,
            "rejected": 8,
            "fixed": 12,
            "lost": 4,
        },
    }
    return panel, {"rows": rows, "metrics": metrics}


class Recount(unittest.TestCase):
    def test_weighted_policy_and_strict_gain(self):
        self.assertEqual(
            verify(*_example()), {"methods": 3, "rows": 48, "oracle": 24, "fixed": 20}
        )

    def test_joint_label_mass_not_world_mass(self):
        panel = {
            "first": [["a"] * 3],
            "second": [[["b"] * 3]],
            "weights": [[2, 2, 3]] * 3,
            "labels": [["x", "a"], ["x", "a"], ["x", "b"]],
        }
        trial = {
            "rows": {k: [[0, 0, 7, 0] for _ in range(9)] for k in ("oracle", "fixed")},
            "metrics": {
                k: {
                    "first": 21,
                    "second": 12,
                    "both": 12,
                    "rejected": 0,
                    "fixed": 4,
                    "lost": 3,
                }
                for k in ("oracle", "fixed")
            },
        }
        self.assertEqual(verify(panel, trial)["fixed"], 12)
        trial["rows"]["oracle"][1][3] = 1
        with self.assertRaises(ValueError):
            verify(panel, trial)

    def test_forbidden_future_inputs(self):
        panel, trial = _example()
        panel["first"] *= 2
        panel["second"] *= 2
        trial["rows"]["oracle"][1][0] = 1
        with self.assertRaises(ValueError):
            verify(panel, trial)
        panel, trial = _example()
        panel["second"][0].append(panel["second"][0][0])
        trial["rows"]["oracle"][1][1] = 2
        with self.assertRaises(ValueError):
            verify(panel, trial)

    def test_bad_rows_and_aggregates(self):
        panel, trial = _example()
        for row in (
            [0, 0, 3, 0],
            [0, 0, 1, 1],
            [0, 0, True, 0],
            [-1, 0, 1, 0],
            [0, 2, 1, 0],
        ):
            changed = deepcopy(trial)
            changed["rows"]["oracle"][0] = row
            with self.assertRaises(ValueError):
                verify(panel, changed)
        for field in trial["metrics"]["other"]:
            changed = deepcopy(trial)
            changed["metrics"]["other"][field] += 1
            with self.assertRaises(ValueError):
                verify(panel, changed)

    def test_suboptimal_or_adaptive_fixed(self):
        for target, source in (
            ("oracle", "fixed"),
            ("fixed", "other"),
            ("fixed", "oracle"),
        ):
            panel, trial = _example()
            for mapping in trial.values():
                mapping[target] = mapping[source]
            with self.assertRaises(ValueError):
                verify(panel, trial)

    def test_invalid_panel(self):
        for field in ("labels", "weights", "first", "second"):
            panel, trial = _example()
            panel[field] = []
            with self.assertRaises(ValueError):
                verify(panel, trial)
