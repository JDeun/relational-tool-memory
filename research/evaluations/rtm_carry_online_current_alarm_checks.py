"""R2266–2280. Verify timing semantics and the separation of adoption criteria."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_alarm_trial as trial

frozen = trial.frozen


class AlarmChecks(unittest.TestCase):
    def test_ties_and_deadline(self):
        x = np.array([[0, 0, -1], [-1, -1, -1], [-1, -1, 0], [-2, 1, 1]])
        np.testing.assert_array_equal(frozen.first_alarm(x), [0, 3, 2, 1])

    def test_delay(self):
        steps = np.array([[1, 2, 4, 63]])
        q = np.zeros((1, 3, 64))
        branches = np.broadcast_to(np.arange(1, 5)[:, None], (1, 3, 4, 64))
        choices = np.array([[[0, 1, 3]], [[-1, -1, -1]]])
        t, p = frozen.forecast(q, branches, steps, choices)
        np.testing.assert_array_equal(t[0, 0], [1, 2, 63])
        np.testing.assert_array_equal(p[0, 0, 0, :4], [0, 0, 0, 1])
        np.testing.assert_array_equal(p[0, 0, 1, :5], [0, 0, 0, 0, 2])
        self.assertFalse(p[0, 0, 2].any() or p[1].any())

    def test_blend_before_decision(self):
        error = np.full((1, 1, 3), 0.1)
        raw = np.zeros((5, 1, 1, 3))
        raw[0, 0, 0, 0] = 0.7
        table = {
            "bounds": np.arange(1, 8) / 8,
            "constant": 0.0,
            "ordinal": np.array([0.0, 1.6, 0, 0, 0, 0, 0, 0]),
            "risk": np.zeros(8),
            "joint": np.zeros((8, 8)),
        }
        j = frozen.policies(error, raw, 0.2, table, np.array([0.1, 0.2, 0.3]))
        self.assertEqual(j[0].item(), 0)
        self.assertEqual(j[frozen.NAMES.index("mix_internal")].item(), 1)
        self.assertEqual(j[frozen.NAMES.index("relationOff")].item(), 3)
        self.assertEqual(j[-1].item(), -1)

    def test_development_replay(self):
        anchor = frozen.read.anchor
        _, x, _, cut = anchor.load(frozen.dev.trial.data.REWARD)
        with np.load(anchor.PATH) as f:
            raw = f["scores"][:, :, :, :3]
        selected = frozen.policies(
            x.numpy()[..., :3, 0, 5], raw, cut, *frozen.calibration()
        )
        for group, (_, names) in frozen.dev.ARCHIVES.items():
            path = frozen.PATH.with_name("rtm-autoresearch-" + group + ".npz")
            with np.load(path) as f:
                for k, c in zip(names, f["choices"], strict=True):
                    n = "table_" + k if group.startswith("2184") else k
                    np.testing.assert_array_equal(
                        selected[frozen.NAMES.index(n)], frozen.dev.trial.choose(c, 4)
                    )
        self.assertTrue((selected[frozen.NAMES.index("slot4")] == 3).all())

    def test_criteria(self):
        protected = {k: {"mean": 0} for k in trial.seal.PROTECT}
        rows = {
            "off": {
                "changed": 0.01,
                "all": {"n": 2, "bounds": [1, 2]},
                "matchedReturn": {"n": 1, "bounds": [1, 3]},
            }
        }
        self.assertTrue(trial.gates(rows, protected, "off"))
        protected["novel"]["mean"] = -0.001
        self.assertFalse(trial.gates(rows, protected, "off"))
        rows["off"]["matchedReturn"]["n"] = 0
        self.assertIsNone(trial.gates(rows, protected, "off"))

    def test_same_check_same_prediction(self):
        p = np.zeros((len(frozen.NAMES), 128, 9, 64))
        c = np.zeros(p.shape[:-1], int)
        c[-1] = -1
        y = np.zeros((128, 64), int)
        phase = np.broadcast_to(np.arange(64) % 5, y.shape)
        m = np.ones(128, bool)
        data = {"forecast": p, "choices": c}
        with patch.object(trial.seal, "DRAWS", 40):
            result = trial.evaluate(data, y, phase, m, m, 1)
            self.assertFalse(
                result["specific"] or result["replicated"] or result["mixed"]
            )
            p[1, 0, 0, 0] = 0.5
            with self.assertRaises(AssertionError):
                trial.evaluate(data, y, phase, m, m, 1)

    def test_parts_by_order_and_repair(self):
        import rtm_carry_online_current_alarm_parts as parts

        starts = np.array([[[1, 4, 1, 4, 4]], [[4, 1, 4, 1, 4]]])
        choices = (starts == 4).astype(int)
        flips = np.array([[0, 2, 2, 3, 2]])
        g = parts.groups(starts, choices, flips)
        self.assertEqual(g[0].sum(), 6)
        self.assertEqual(g[1].sum(), 6)
        for j in range(4):
            self.assertTrue(g[2 + j, 0, j, 6:].all())
            self.assertFalse(g[2 + j, 0, j, :6].any())
        self.assertFalse(g[:, :, 4].any())
