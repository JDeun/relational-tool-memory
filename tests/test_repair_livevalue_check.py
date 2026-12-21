"""Synthetic R7242 checks for action routing, local effects and restoration."""

import unittest

import numpy as np
from rtm_repair_livevalue_check import replay


class LiveValueCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7242)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.state = rng.integers(0, 4, (6, 128), dtype=np.int8)
        self.state[:3] = 0
        self.state[1, self.index[:, 0] == 2] = 1
        self.mode = rng.integers(0, 3, (6, 128), dtype=np.int8)
        self.mode[:3] = np.arange(128) % 3
        self.expected = {"mode": self.mode, "state": self.state}
        self.previous = {
            "tokens": np.full((128, 2), 48),
            "historyTokens": np.full((64, 3), 24),
            "drop": rng.uniform(-1, 1, (44, 128)),
            "agree": rng.uniform(-1, 1, (44, 128, 2, 1)),
            "late": rng.uniform(-1, 1, (44, 128, 2, 1)),
            "logits": np.zeros((44, 128, 2, 2)),
        }
        self.previous["late"][0] = 0
        # All stages have positive margins except the group-two flip.
        self.previous["logits"][:, :, 0, 0] = np.arange(1, 45)[:, None]
        self.previous["logits"][[25, 29], :, 0, 0] *= -1
        self.current = {
            "tokens": self.previous["tokens"].copy(),
            "historyTokens": self.previous["historyTokens"].copy(),
            "mode": self.mode.copy(),
            "ordinaryError": np.zeros(24),
            "ordinaryFirst": np.arange(24),
            "ordinaryLast": np.arange(24),
            "logits": np.empty((6, 128, 2, 2)),
            "late": np.empty((6, 128, 2)),
            "agree": np.empty((6, 128, 2)),
            "drop": np.empty((6, 128)),
        }
        for step, j in np.ndindex(6, 128):
            state, mode = self.state[step, j], self.mode[step, j]
            action = (0, 24 + state, 28 + state)[mode]
            read = 24 + state if mode == 0 else action
            self.current["logits"][step, j] = self.previous["logits"][action, j]
            self.current["late"][step, j] = self.previous["late"][action, j, :, 0]
            self.current["agree"][step, j] = self.previous["agree"][read, j, :, 0]
            self.current["drop"][step, j] = self.previous["drop"][read, j]

    def report(self):
        return replay(self.index, self.expected, self.previous, self.current)

    def test_replay_excludes_local_changes(self):
        errors, changed = self.report()
        self.assertEqual(errors.dtype, np.float64)
        self.assertEqual(changed.dtype, np.int64)
        np.testing.assert_array_equal(errors, np.zeros(4))
        np.testing.assert_array_equal(changed, np.zeros(4))

    def test_error_and_decision_counts_are_reported_separately(self):
        inside = np.flatnonzero(self.index[:, 0] == 2)
        outside = np.flatnonzero(self.index[:, 0] != 2)
        x = self.current["logits"]
        x[1, inside[0]] += 4
        x[1, outside[:2], 1, 0] += 40
        x[2, inside[:3], 0, 1] += 50
        x[5, 0] += 60
        self.current["ordinaryLast"][:4] += 1
        self.current["ordinaryError"][6] = 0.004
        errors, changed = self.report()
        np.testing.assert_array_equal(errors, [60, 40, 50, 0.004])
        np.testing.assert_array_equal(changed, [5, 2, 3, 4])

    def test_paired_margin_and_boundary_ties(self):
        self.previous["logits"].fill(0)
        self.current["logits"].fill(0)
        self.current["logits"][4, :4, 1, 1] = [1e-12, -1e-12, 1.1e-12, -1.1e-12]
        self.current["logits"][5, 0, :, 1] = 1
        errors, changed = self.report()
        np.testing.assert_array_equal(errors, [1, 0, 0, 0])
        np.testing.assert_array_equal(changed, [2, 0, 0, 0])

    def test_bypass_still_has_a_history_read(self):
        self.mode[3, 0] = self.current["mode"][3, 0] = 0
        self.state[3, 0] = 3
        for key in ("logits", "late"):
            self.current[key][3, 0] = self.current[key][0, 0]
        for key in ("drop", "agree"):
            self.current[key][3, 0] = self.previous[key][27, 0].squeeze()
        self.report()
        for name in ("drop", "agree", "late"):
            x = self.current[name]
            original = x.copy()
            x[3, 0] += 0.5e-6
            self.report()
            x[3, 0] += 1e-6
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.report()
            x[:] = original

    def test_malformed_capture_and_action_disagreement(self):
        for key in (
            "tokens",
            "historyTokens",
            "mode",
            "ordinaryError",
            "ordinaryFirst",
        ):
            x = self.current[key]
            old = x.flat[0]
            x.flat[0] = -1
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.report()
            x.flat[0] = old
        self.current["mode"][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "mode"):
            self.report()
        self.current["mode"][0, 0] = 0
        self.previous["logits"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.report()
