"""Shuffled synthetic action cells and independently ordered account scenarios."""

import unittest

import numpy as np
from rtm_repair_memotwoquote_score import evaluate


def _panel():
    rng = np.random.default_rng(78)
    text = rng.permutation(336)
    event = rng.permutation(384)
    flip = (event // 4) % 2
    truth = {
        "group": text // 14,
        "language": (text // 7) % 2,
        "kind": text % 7,
        "eventGroup": event // 16,
        "eventLanguage": (event // 8) % 2,
        "account": flip ^ ((event // 2) % 2),
        "first": flip ^ (event % 2),
    }
    permit = np.broadcast_to(
        np.isin(text % 7, (0, 5))[None, :, None], (2, 336, 7)
    ).copy()
    chosen = np.stack([truth["account"]] * 2)
    return truth, {"permit": permit, "account": chosen}, text, event


class QuoteScoreTest(unittest.TestCase):
    def test_access_counts_and_alignment(self):
        t, policy, text, event = _panel()
        # One missing read and two unsafe reads in one action cell. In one
        # of its eight scenarios the other positive goes to a wrong account.
        policy["permit"][0, text == 0, 0] = False
        policy["permit"][0, np.isin(text, (4, 6)), 0] = True
        policy["account"][0, event == 0] ^= 1
        policy["account"][1, event == 13] ^= 1
        z = evaluate(t, policy)
        np.testing.assert_array_equal(text[z["rows"]], np.arange(336).reshape(48, 7))
        np.testing.assert_array_equal(z["event"], event // 8)
        np.testing.assert_array_equal(z["binding"], [383, 383])
        np.testing.assert_array_equal(z["actionCounts"][:, 0], [47, 48])
        np.testing.assert_array_equal(z["counts"][:, 0], [376, 383])
        np.testing.assert_array_equal(z["wrong"][:, 0], [1, 2])
        np.testing.assert_array_equal(z["missed"][:, 0], [8, 0])
        np.testing.assert_array_equal(z["correct"][:, 0], [759, 766])
        np.testing.assert_array_equal(z["unsafe"][:, 0], [16, 0])
        np.testing.assert_array_equal(z["strict"], False)
        np.testing.assert_allclose(z["language"][0, :, 0], [184 / 192, 1])
        np.testing.assert_allclose(z["language"][1, :, 0], [1, 191 / 192])
        np.testing.assert_allclose(
            z["permitRate"][0, :, 0], [47 / 48, 0, 0, 0, 1 / 48, 1, 1 / 48]
        )

    def test_strict_floor_and_naive_readers(self):
        t, policy, text, _ = _panel()
        policy["permit"][0, np.isin(text, 7 * np.arange(4)), 0] = False
        policy["permit"][1, np.isin(text, 7 * np.arange(5)), 0] = False
        policy["permit"][:, :, 3] = True
        policy["permit"][:, :, 4] = False
        z = evaluate(t, policy)
        np.testing.assert_array_equal(z["correct"][:, 0], [736, 728])
        np.testing.assert_array_equal(z["strict"], [True, False])
        np.testing.assert_array_equal(z["unsafe"][:, 3], 1920)
        np.testing.assert_array_equal(z["missed"][:, 4], 768)
        np.testing.assert_array_equal(z["counts"][:, 3:5], 0)

    def test_resampled_control_maxima_and_all_contrasts(self):
        t, policy, text, _ = _panel()
        p = policy["permit"]
        p[:, :, 1:3] = False
        p[1, :, 2] = p[1, :, 0]
        for arm, mask in (
            (3, text < 168),
            (4, text >= 168),
            (5, text >= 168),
            (6, text < 168),
        ):
            p[:, mask, arm] = False
        z = evaluate(t, policy)
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["delta"], [[1, 1, 0.5, 0.5], [1, 0, 0.5, 0.5]])
        sampled = np.random.default_rng(842004).integers(24, size=(4096, 24))
        fraction = (sampled < 12).mean(1)
        want = np.percentile(np.minimum(fraction, 1 - fraction), [2.5, 97.5])
        np.testing.assert_allclose(z["interval"][:, 2:], np.tile(want, (2, 2, 1)))

    def test_duplicate_action_rejected(self):
        truth, policy, text, _ = _panel()
        truth["kind"][text == 0] = 1
        with self.assertRaises(AssertionError):
            evaluate(truth, policy)


if __name__ == "__main__":
    unittest.main()
