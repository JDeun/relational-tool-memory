"""Synthetic confirmation, source repair and hindsight comparisons."""

import unittest

import numpy as np
import rtm_repair_memodayproofread_score as score


def fixture():
    p = np.arange(64)
    source = p % 2
    choice = source ^ (p % 4 == 0)
    select = (p % 8 == 0).astype(np.int64)
    obs = {
        "choice": choice,
        "selected": select,
        "corrected": np.where(select, source, choice),
    }
    reports = np.tile([[0, 0], [1, 1], [1, 0], [0, 1]], (64, 1, 1))
    truth = {"source": source, "truth": reports, "target": reports[p, :, source]}
    pred = np.zeros((2, 2, 64, 4, 2, 4), dtype=np.int64)
    pred[:, :, :, 2] = reports.transpose(0, 2, 1)
    pred[:, :, :, 3] = 1 - pred[:, :, :, 2]
    rebuild = np.stack([reports[p, :, 1 - choice], reports[p, :, choice]], axis=1)
    return obs, {"pred": pred, "rebuild": np.tile(rebuild, (2, 2, 1, 1, 1))}, truth


class ProofreadTests(unittest.TestCase):
    def test_improvements_and_harm_relative_to_initial(self):
        out = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        eq(out["sourceHits"], [48, 56, 50, 64])
        eq(out["hits"][0, 0, 2], [224, 240, 228, 256])
        eq(out["hits"][1, 1, 3], [32, 16, 28, 0])
        eq(out["improved"][0, 1, 2], [0, 16, 4, 32])
        eq(out["harmed"][1, 0, 3], [0, 16, 4, 32])
        eq(out["hits"], out["hits"][..., :1] + out["improved"] - out["harmed"])
        eq(out["damagedMatch"], 256)
        eq(out["restoredMatch"], 256)
        eq(out["delta"], 32 / 256)
        eq(out["passed"], True)
        eq(out["possible"], True)
        self.assertTrue(out["sourcePass"])

    def test_hindsight_uses_one_bit_for_four_requests(self):
        obs, responses, truth = fixture()
        # Each instruction gets two right. Picking per request would yield four.
        pred = responses["pred"]
        pred[0, 0, :, 2, 0] = truth["target"] ^ np.array([1, 1, 0, 0])
        pred[0, 0, :, 2, 1] = truth["target"] ^ np.array([0, 0, 1, 1])
        pred[1, 0, :, 0] = truth["target"][:, None]
        pred[1, 0, :6, 0, :, 0] ^= 1
        pred[1, 1, :, 0] = truth["target"][:, None]
        pred[1, 1, :5, 0, :, 0] ^= 1
        out = score.summarize(obs, responses, truth)
        self.assertEqual(out["hindsight"][0, 0, 2], 128)
        self.assertEqual(out["hindsight"][1, 0, 3], 128)
        np.testing.assert_array_equal(out["possible"], [[False, True], [True, False]])

    def test_uniform_expectation_and_exact_source_threshold(self):
        obs, responses, truth = fixture()
        selection = obs["selected"]
        selection[32:] = np.roll(selection[32:], 1)
        obs["corrected"] = np.where(selection, truth["source"], obs["choice"])
        out = score.summarize(obs, responses, truth)
        self.assertTrue(out["sourcePass"])
        np.testing.assert_array_equal(out["sourceHits"], [48, 52, 50, 64])
        obs["choice"][63] ^= 1
        obs["corrected"][63] ^= 1
        out = score.summarize(obs, responses, truth)
        np.testing.assert_array_equal(out["sourceHits"], [47, 51, 49.125, 64])
        self.assertEqual(out["improved"][0, 0, 2, 2], 4.25)
        self.assertFalse(out["sourcePass"])

    def test_six_gains_and_family_resampling(self):
        obs, responses, truth = fixture()
        pred = responses["pred"]
        pred[:, :, :, 2] = truth["target"][:, None]
        pred[0, 0, :24:4, 2, 1, 0] ^= 1
        pred[0, 1, :20:4, 2, 1, 0] ^= 1
        pred[1, 0, :8:4, 2, 1, :3] ^= 1
        out = score.summarize(obs, responses, truth)
        np.testing.assert_array_equal(out["delta"] * 256, [[6, 5], [6, 0]])
        np.testing.assert_array_equal(out["passed"], [[True, False], [False, False]])
        self.assertEqual(out["ci"][1, 0, 0], 0)

    def test_rebuilt_states_use_original_instructions(self):
        args = fixture()
        args[1]["rebuild"][1, 0, 0, 1, 2] ^= 1
        args[1]["rebuild"][0, 1, 0, 0, 2] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["damagedMatch"], [[256, 255], [256, 256]])
        np.testing.assert_array_equal(out["restoredMatch"], [[256, 256], [255, 256]])

    def test_extra_call_or_hidden_correction_rejected(self):
        args = fixture()
        args[0]["selected"][4] = 1
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[0]["corrected"][4] ^= 1
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
