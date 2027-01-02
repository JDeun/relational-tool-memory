import unittest
from unittest.mock import patch

from rtm_dialog_trial import beliefs, count, exercise, order, policy


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.book = {
            "labels": [["x", "y"], ["x", "z"]],
            "first": [["r", "r"]],
            "second": [[["a", "b"]]],
        }

    def test_exercise(self):
        d = policy.plan(self.book, [1, 1], [0, 1])
        c = exercise(d, self.book["labels"], [("r", "a"), ("r", "b")])
        self.assertEqual(
            c, {"edits": 2, "restored": 2, "changed": 2, "recovered": 2, "lost": 0}
        )

    def test_metrics(self):
        actual = count(
            [[0, 0, 1, 0], [0, 0, 2, 1], [0, 0, 1, 0], [0, 0, 3, 0]],
            self.book["labels"],
            [[7, 3], [3, 7]],
        )
        self.assertEqual(
            actual,
            {
                "first": 20,
                "second": 13,
                "both": 13,
                "rejected": 6,
                "fixed": 6,
                "lost": 7,
            },
        )

    def test_no_access(self):
        data = {**self.book, "weights": [[2, 3], [4, 5]]}

        def record(a, m, b):
            self.assertEqual(set(a), {"first", "second"})
            self.assertEqual(set(b), set(a))
            self.assertEqual(
                m,
                [
                    [data["weights"][i][j] for j in order("train", 2)]
                    for i in order("train", 2)
                ],
            )
            return {"linear": [[1, 2], [3, 4]]}, {}

        with patch("rtm_dialog_trial.train_beliefs", side_effect=record):
            result, _ = beliefs(
                data, {**data, "labels": [None, None], "weights": None}, "B"
            )
        idx = order("B", 2)
        self.assertEqual(result["linear"][idx[1]][idx[0]], 3)
