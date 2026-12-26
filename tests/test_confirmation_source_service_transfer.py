import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_transfer as t


class TestCITransfer(unittest.TestCase):
    def test_training_overlap_is_removed_before_projection(self):
        v = {
            "head": np.array(["a", "b", "c"]),
            "start": np.array([1000, 2000, 4000]),
            "y": np.array([0, 2, 1]),
            "pr": np.array([0, 1, 1], bool),
            "limits": np.array([2, 9]),
            "x": np.arange(48).reshape(3, 2, 8),
        }
        stats = {"excluded": {}}
        t.filter_training(v, ["b"], stats)
        np.testing.assert_array_equal(v["head"], ["a", "c"])
        np.testing.assert_array_equal(v["x"][:, 0, 0], [0, 32])
        np.testing.assert_array_equal(v["limits"], [2, 9])
        self.assertEqual(stats["hours"], 2)
        self.assertEqual(stats["classes"], [1, 1, 0])
        with self.assertRaises(ValueError):
            t.filter_training(v, ["a", "c"], stats)

    def test_knn_veto_is_per_cell(self):
        shape = (2, 3, len(t.score.ARMS) - 1)
        d = np.full(shape, 0.1)
        r = {
            "passed": np.ones((2, 3, 2), bool),
            "difference": d,
            "interval": np.stack((d / 2, d * 2), -1),
        }
        j = t.score.ARMS.index("knn64") - 1
        d[0, 2, j] = 0.0009
        r["interval"][1, 0, j, 0] = 0
        t.stricter_gate(r, True)
        self.assertTrue(r["passed"][..., 0].all())
        np.testing.assert_array_equal(r["passed"][..., 1], [[1, 1, 0], [0, 1, 1]])

    def test_choices_do_not_refit(self):
        trust = t.policy.trust
        choices = {
            "ageCut": 2.0,
            "weights": [0.0] * len(trust.ARMS),
            "selected": "frequency",
        }
        with self.assertRaisesRegex(ValueError, "mixture"):
            trust.evaluate_choices({**choices, "weights": [0.1]}, {}, "direct")
        with self.assertRaisesRegex(ValueError, "direct"):
            trust.evaluate_choices(choices, {}, "direct", ("hidden",))
