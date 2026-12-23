"""Synthetic checks of the conditional edit verifier and threshold boundaries."""

import unittest

import numpy as np
import rtm_repair_memodayanchorread_score as score
import rtm_repair_memodayanchorread_verify as verify
from test_repair_memodaythin_verify import fixture as prior
from test_repair_memodaythin_verify import set_prediction


def fixture():
    obs, ep, raw, lock, truth = prior()
    for row in raw:
        gate = np.zeros_like(row["timedPred"])
        gate[3, :, :2] = 1
        row["timedGate"] = gate
    return obs, ep, raw, lock, truth


def replay(obs, ep, raw, lock, truth):
    scored = score.summarize(raw, ep, lock, truth)
    return verify.verify(obs, ep, raw, lock, truth, scored)


class AnchorReadVerifyTests(unittest.TestCase):
    def test_full_replay_and_trigger_restriction(self):
        args = fixture()
        out = replay(*args)
        np.testing.assert_array_equal(out["gateCounts"][0], [128, 64, 0])
        np.testing.assert_array_equal(out["sensitivity"], 128)
        for key in ("safety", "passed", "edit", "strong", "unique"):
            np.testing.assert_array_equal(out[key], True)
        raw, lock, truth = args[2:]
        raw[0]["timedGate"][3, 0, 0] = 0
        pred = truth["target"].copy()
        pred[1, 1] ^= 1
        pred[2, 2] ^= 1
        set_prediction(raw, lock, 0, 3, pred)
        out = replay(*args)
        np.testing.assert_array_equal(out["gateCounts"][0], [127, 63, 1])
        self.assertFalse(out["safety"][0])

    def test_own_changes_use_observed_rerun_and_conflict_threshold(self):
        args = fixture()
        raw, lock, truth = args[2:]
        for i, n in enumerate((32, 31)):
            trials = lock["intervention"][i]
            trials[1] = truth["target"]
            trials[1, :n, 2] ^= 1
            trials[2, :2, 0] ^= 1
            raw[i]["interventionScore"][:] = trials
        out = replay(*args)
        np.testing.assert_array_equal(out["sensitivity"], [[32, 0], [31, 0]])
        np.testing.assert_array_equal(out["safety"], True)
        np.testing.assert_array_equal(out["passed"], [True, False])
        lock["intervention"][0, 0, 0, 2] ^= 1
        lock["intervention"][1, 2, 2, 0] ^= 1
        for i in range(2):
            raw[i]["interventionScore"][:] = lock["intervention"][i]
        out = replay(*args)
        np.testing.assert_array_equal(out["sensitivity"][:, 0], [31, 31])
        np.testing.assert_array_equal(out["safety"], False)

    def test_four_edit_gains_and_six_primary_gains(self):
        args = fixture()
        raw, lock, truth = args[2:]
        for i in range(2):
            for arm, n in ((4, 4 - i), (0, 5 + i)):
                pred = truth["target"].copy()
                pred[: 2 * n : 2, 0] ^= 1
                set_prediction(raw, lock, i, arm, pred)
        out = replay(*args)
        np.testing.assert_array_equal(out["passed"], [False, True])
        np.testing.assert_array_equal(out["edit"], [True, False])
        np.testing.assert_array_equal(out["strong"], False)
        pred = truth["target"].copy()
        pred[[0, 1, 32, 33], 2:] ^= 1
        set_prediction(raw, lock, 1, 5, pred)
        out = replay(*args)
        self.assertEqual(out["ci"][1, 5, 0], 0)
        self.assertFalse(out["passed"][1])

    def test_equal_goodput_is_insufficient_and_missing_energy_is_invalid(self):
        args = fixture()
        raw = args[2]
        raw[0]["wallMs"][1] = [100, 100, 50, 50]
        raw[1]["wallMs"][6] = [100, 100, 50, 50]
        out = replay(*args)
        self.assertEqual(out["goodput"][0, 1], out["goodput"][0, 3])
        self.assertEqual(out["p95"][0, 1], out["p95"][0, 3])
        np.testing.assert_array_equal(out["strong"], [False, True])
        np.testing.assert_array_equal(out["unique"], False)
        args = fixture()
        args[2][0]["mJ"][1, 3] = -1
        args[2][1]["mJ"][6, 5] = -1
        out = replay(*args)
        self.assertEqual(out["joulesPerCorrect"][0, 1], -1)
        np.testing.assert_array_equal(out["strong"], [False, True])
        np.testing.assert_array_equal(out["unique"], False)

    def test_restoration_and_arithmetic_checks(self):
        args = fixture()
        args[3]["intervention"][0, 3, 1, 1] ^= 1
        args[2][0]["interventionScore"][:] = args[3]["intervention"][0]
        args[2][1]["mathScores"][4, 1, 7] = 1
        out = replay(*args)
        np.testing.assert_array_equal(out["arithmeticChanged"], [0, 1])
        np.testing.assert_array_equal(out["passed"], False)
        np.testing.assert_array_equal(out["safety"], False)

    def test_changed_gates_locks_and_scores_are_detected(self):
        obs, ep, raw, lock, truth = fixture()
        scored = score.summarize(raw, ep, lock, truth)
        raw[1]["timedGate"][3, 0, 0] = 2
        with self.assertRaises(ValueError):
            verify.verify(obs, ep, raw, lock, truth, scored)
        raw[1]["timedGate"][3, 0, 0] = 0
        with self.assertRaises(AssertionError):
            verify.verify(obs, ep, raw, lock, truth, scored)
        raw[1]["timedGate"][3, 0, 0] = 1
        lock["pred"][0, 1, 0, 0] ^= 1
        with self.assertRaises(AssertionError):
            verify.verify(obs, ep, raw, lock, truth, scored)
        lock["pred"][0, 1, 0, 0] ^= 1
        scored["p95"][0, 3] += 1
        with self.assertRaises(AssertionError):
            verify.verify(obs, ep, raw, lock, truth, scored)


if __name__ == "__main__":
    unittest.main()
