"""Synthetic two-task checks of the independent R8919 replay."""

import unittest

import numpy as np
import rtm_repair_memodaythin_score as score
import rtm_repair_memodaythin_verify as verify


def fixture():
    i = np.arange(64)
    choice = i % 2
    calls = i % 8 < 3
    changed = (i % 3 == 0).astype(np.int64)
    group = np.where(calls, 0, np.where(changed, 1, 2))
    probe = np.column_stack((np.full(64, 2), np.full(64, 3), 2 + choice))
    probe[~calls] = -1
    history = np.tile([0, 1, 0], (64, 2, 1))
    history[:, :, 2] = choice[:, None]
    history[calls, :, 2] ^= 1
    obs = {"histories": history, "probe": probe, "calls": calls, "changed": changed}
    ep = {"choice": choice, "group": group}
    source = choice ^ (i % 4 == 0)
    reports = np.tile([[0, 0], [1, 1], [1, 0], [0, 1]], (64, 1, 1))
    target = reports[i, :, source]
    truth = {"source": source, "truth": reports, "target": target}

    def panel():
        pred = np.tile(target, (7, 1, 1))
        pred[[0, 1, 2, 4, 5, 6], :, 0] ^= 1
        interventions = np.tile(target, (4, 1, 1))
        interventions[1] ^= 1
        wall = np.full(pred.shape, 100.0)
        wall[0] = 110
        return {
            "timedPred": pred,
            "timedScore": pred.astype(np.float64),
            "interventionScore": interventions.astype(np.float64),
            "mathScores": np.zeros((64, 2, 8)),
            "arithmetic": np.zeros(64, dtype=np.int64),
            "wallMs": wall,
            "peakExtra": np.full_like(pred, 100),
            "mJ": np.tile([10, 1010], (7, 8, 1)),
        }

    raw = [panel(), panel()]
    lock = {
        "pred": np.stack([x["timedPred"] for x in raw]),
        "intervention": np.stack([x["interventionScore"] > 0 for x in raw]).astype(
            np.int64
        ),
    }
    return obs, ep, raw, lock, truth


def replay(obs, ep, raw, lock, truth):
    scored = score.summarize(raw, ep, lock, truth)
    return verify.verify(obs, ep, raw, lock, truth, scored)


def set_prediction(raw, lock, model, arm, pred):
    raw[model]["timedScore"][arm] = pred
    raw[model]["timedPred"][arm] = pred
    lock["pred"][model, arm] = pred


class ThinVerifyTests(unittest.TestCase):
    def test_every_field_and_zero_tie(self):
        out = replay(*fixture())
        eq = np.testing.assert_array_equal
        eq(out["sourceHits"], 48)
        eq(out["hits"][0], [192, 192, 192, 256, 192, 192, 192])
        eq(out["byGroup"].sum(-1), out["hits"])
        eq(out["changed"][1], [0, 256, 0, 0])
        eq(out["externalChanged"], 64)
        eq(out["arithmeticHits"], 64)
        eq(out["ci"][..., 0], out["delta"])
        eq(out["ci"][..., 1], out["delta"])
        eq(out["goodput"][:, 3], 10)
        eq(out["joulesPerCorrect"][:, 3], 8 / 256)
        for flag in ("safety", "passed", "middle", "efficient", "strong", "unique"):
            eq(out[flag], True)

    def test_interventions_compare_to_the_timed_soft_path(self):
        args = fixture()
        raw, lock = args[2:4]
        for model, n in enumerate((2, 3)):
            lock["intervention"][model, 0, :, :] ^= 1
            lock["intervention"][model, 2, :n, 0] ^= 1
            raw[model]["interventionScore"][:] = lock["intervention"][model]
        out = replay(*args)
        np.testing.assert_array_equal(out["changed"][:, 2], [2, 3])
        np.testing.assert_array_equal(out["passed"], [True, False])
        lock["intervention"][0, 3, 5, 0] ^= 1
        raw[0]["interventionScore"][:] = lock["intervention"][0]
        self.assertFalse(replay(*args)["safety"][0])

    def test_arithmetic_changes_count_even_when_both_are_wrong(self):
        args = fixture()
        args[2][1]["mathScores"][0, 0, 1] = 2.0
        args[2][1]["mathScores"][0, 1, 2] = 2.0
        out = replay(*args)
        np.testing.assert_array_equal(out["arithmeticHits"][1], [63, 63])
        np.testing.assert_array_equal(out["arithmeticChanged"], [0, 1])
        np.testing.assert_array_equal(out["safety"], [True, False])

    def test_cost_gates_and_unavailable_energy(self):
        args = fixture()
        raw, lock, truth = args[2:]
        for i in (0, 1):
            set_prediction(raw, lock, i, 0, truth["target"])
            raw[i]["mJ"][0, :, 1] += 1
        raw[1]["wallMs"][0, 0, 0] -= 1
        raw[0]["mJ"][6, 0] = -1
        raw[1]["peakExtra"][3, 0, 0] += 1
        out = replay(*args)
        np.testing.assert_array_equal(out["efficient"], [True, False])
        np.testing.assert_array_equal(out["strong"], [True, False])
        np.testing.assert_array_equal(out["unique"], False)
        self.assertEqual(out["joulesPerCorrect"][0, 6], -1)
        set_prediction(raw, lock, 0, 1, 1 - truth["target"])
        out = replay(*args)
        self.assertEqual(out["joulesPerCorrect"][0, 1], -1)
        self.assertFalse(out["strong"][0])

    def test_family_unit_and_six_hit_threshold(self):
        args = fixture()
        raw, lock, truth = args[2:]
        for i in (0, 1):
            pred = truth["target"].copy()
            pred[: 12 - 2 * i : 2, 1] ^= 1
            set_prediction(raw, lock, i, 4, pred)
        out = replay(*args)
        np.testing.assert_array_equal(out["delta"][:, 4] * 256, [6, 5])
        np.testing.assert_array_equal(out["passed"], [True, False])
        pred = truth["target"].copy()
        pred[[0, 1, 32, 33], :2] ^= 1
        set_prediction(raw, lock, 0, 4, pred)
        out = replay(*args)
        self.assertEqual(out["ci"][0, 4, 0], 0)
        self.assertFalse(out["passed"][0])

    def test_corrupted_lock_and_timed_record_are_detected(self):
        for key in ("pred", "intervention"):
            args = fixture()
            args[3][key][0, 0, 0, 0] ^= 1
            with self.assertRaises(AssertionError):
                replay(*args)
        args = fixture()
        args[2][0]["timedPred"][0, 0, 0] ^= 1
        with self.assertRaises(AssertionError):
            replay(*args)
        args = fixture()
        args[2][0]["interventionScore"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            replay(*args)

    def test_wrong_choices_and_score_tampering_are_detected(self):
        args = fixture()
        args[1]["choice"][0] ^= 1
        with self.assertRaises(AssertionError):
            replay(*args)
        obs, ep, raw, lock, truth = fixture()
        scored = score.summarize(raw, ep, lock, truth)
        scored["ci"][1, 5, 0] += 0.1
        with self.assertRaises(AssertionError):
            verify.verify(obs, ep, raw, lock, truth, scored)


if __name__ == "__main__":
    unittest.main()
