"""Independent invented endpoints to exercise confidence and matched masks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_compass as trial


def example():
    z = np.array([0.6, -1.0, 0.2499, 0.25, 0.25, 0.25, -0.9, 0.0])
    o = np.array(
        [
            [0.05, -0.1],
            [-0.08, -0.07],
            [0.05, -0.05],
            [0.25, -0.1],
            [-0.12, -0.12],
            [0.01, 0.02],
            [-0.10, 0.09],
            [-0.25, 0.15],
        ]
    )
    p = np.array([0.6, 0.25, 0.5, -0.7, -0.2499, -0.5, 0.4, 1.0])
    full = np.stack((np.ones_like(o), -np.ones_like(o))).astype(np.float32)
    widths = np.arange(1, 17, dtype=np.int64).reshape(2, 8)
    chosen = np.array(
        [
            [0.3, -0.33],
            [0.01, 0.32],
            [0.9, 0.75],
            [0.8, 0.9],
            [0.8, 0.9],
            [0.03, 0.01],
            [0.35, -0.3],
            [0.9, 0.3],
        ]
    )
    edits = {
        "pair_edited": chosen,
        "pair_direct": chosen.copy(),
        "vote_edited": o.copy(),
        "reverse_edited": -chosen,
    }
    policy = trial.decide(z, o, p, full, widths, edits)
    return {"z": z, "orientation": o, "pairScores": p, **edits, **policy}, full, widths


class Decisions(unittest.TestCase):
    def test_matched_coverage_can_disagree(self):
        raw, full, widths = example()
        self.assertTrue(trial.scalar_check(raw, full, widths))
        np.testing.assert_array_equal(raw["selected"], [1, 1, 0, 0, 0, 1, 1, 0])
        self.assertEqual(
            raw["stop"][3].all(1).tolist(),
            [True, True, False, True, False, False, True, False],
        )
        for k in (4, 6, 8):
            np.testing.assert_array_equal(raw["stop"][3], raw["stop"][k])
        np.testing.assert_array_equal(raw["pred"][0, 3, 1], [True, True])
        np.testing.assert_array_equal(raw["pred"][0, 6, 1], [False, False])
        np.testing.assert_array_equal(raw["pred"][0, 3, 6], [True, False])
        np.testing.assert_array_equal(raw["pred"][0, 8, 6], [True, True])
        np.testing.assert_array_equal(raw["pred"][1, 3, 3], [True, False])
        np.testing.assert_array_equal(raw["pred"][1, 3, 7], [False, False])
        self.assertTrue(raw["stop"][2, 5].all())

    def test_independent_rejection(self):
        for key, idx in (
            ("pred", (1, 6, 1, 0)),
            ("stop", (1, 2, 0)),
            ("eligible", 4),
            ("scales", (0, 1, 0)),
            ("work", (2, 0)),
        ):
            raw, full, widths = example()
            raw[key][idx] = 1 - raw[key][idx]
            with self.assertRaises(ArithmeticError):
                trial.scalar_check(raw, full, widths)

    def test_folds_never_query_the_held_labels(self):
        h = np.zeros((96, 2, 3), dtype=np.float32)
        ref = np.zeros((96, 6), dtype=np.int64)
        ref[:, 0] = np.arange(96) // 32
        ref[:, 3] = np.arange(96) // 4
        with patch.object(
            trial, "targets", return_value=(np.zeros((8, 4, 2), bool),)
        ) as get:
            for panel in range(3):
                get.reset_mock()
                held, train, y = trial.train_fold(h, ref, panel)
                self.assertEqual(int(held.sum()), 32)
                self.assertEqual(y.shape, (64, 2))
                self.assertEqual(train.shape, (64, 2, 3))
                expected = [s[1] for i, s in enumerate(trial.SOURCES) if i != panel]
                self.assertEqual([a.args[0] for a in get.call_args_list], expected)
            ref[0, 3] = ref[-1, 3]
            with self.assertRaises(ValueError):
                trial.train_fold(h, ref, 0)

    def test_no_support_on_abstained_relations(self):
        z = np.array([0.0, -0.24999, 0.24, 0.2499])
        o = np.zeros((4, 2))
        p = np.ones(4)
        self.assertFalse(trial.evidence(z, o, p)["scales"].any())
        p[0] = np.nan
        with self.assertRaises(ValueError):
            trial.evidence(z, o, p)
