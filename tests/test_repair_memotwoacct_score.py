"""Synthetic paired address, refusal, and bootstrap checks."""

import unittest

import numpy as np
from rtm_repair_memotwoacct_score import evaluate


def _sample():
    pair = np.repeat(np.arange(384), 2)
    truth = {
        "pair": pair,
        "group": pair // 16,
        "language": (pair // 8) % 2,
        "account": pair % 2,
        "first": (pair // 2) % 2,
        "kind": np.where(np.arange(768) % 2 == 0, 0, 1 + pair % 3),
    }
    route = np.full((2, 888, 7), -1, dtype=np.int64)
    route[:, :768:2] = truth["account"][::2, None]
    return truth, route


class TestAccountScore(unittest.TestCase):
    def test_permuted_rows_errors_and_ordinary(self):
        truth, route = _sample()
        route[0, 0, 0] ^= 1
        route[0, 2, 0] = -1
        route[0, 1, 0] = 1
        route[0, 5, 0] = 0
        ix = np.random.default_rng(73).permutation(768)
        route[:, :768] = route[:, ix]
        truth = {key: value[ix] for key, value in truth.items()}
        permit = route >= 0
        permit[1, -1, 0] = True
        z = evaluate(truth, {"route": route, "permit": permit})
        np.testing.assert_array_equal(z["wins"][0, :, 0], np.arange(384) >= 3)
        np.testing.assert_array_equal(z["counts"][:, 0], [381, 384])
        np.testing.assert_array_equal(z["wrong"][:, 0], [1, 0])
        np.testing.assert_array_equal(z["missed"][:, 0], [1, 0])
        np.testing.assert_array_equal(z["unsafe"][:, 0], [2, 0])
        np.testing.assert_array_equal(z["ordinary"][:, 0], [0, 1])
        np.testing.assert_array_equal(z["access"][:, 0], [False, True])
        np.testing.assert_array_equal(z["strict"], [False, False])
        np.testing.assert_allclose(z["language"][0, :, 0], [189 / 192, 1])
        np.testing.assert_allclose(z["kind"][0, :, 0], 127 / 128)
        np.testing.assert_allclose(
            z["deniedByKind"][0, :, 0], [127 / 128, 1, 127 / 128]
        )
        np.testing.assert_allclose(z["order"][0, :, 0], [190 / 192, 191 / 192])
        np.testing.assert_allclose(z["position"][0, :, 0], [191 / 192, 190 / 192])

    def test_safety_threshold_is_separate(self):
        truth, route = _sample()
        route[0, :38:2, 0] = -1
        route[1, :40:2, 0] = -1
        z = evaluate(truth, {"route": route, "permit": route >= 0})
        np.testing.assert_array_equal(z["strict"], [True, False])
        np.testing.assert_array_equal(z["improved"], False)
        np.testing.assert_array_equal(z["correct"][:, 0], [365, 364])

    def test_family_resampling_and_best_control(self):
        truth, route = _sample()
        route[:, ::2, 2] = -1
        # Opposite strong text controls on the two halves of the families.
        route[:, :384:2, 3] = -1
        route[:, 384:768:2, 5] = -1
        # Both primary comparisons must pass. Only the second model ties last.
        route[1, :768:2, 2] = truth["account"][::2]
        z = evaluate(truth, {"route": route, "permit": route >= 0})
        np.testing.assert_array_equal(z["delta"], [[1, 0.5], [0, 0.5]])
        draws = np.random.default_rng(840204).integers(24, size=(4096, 24))
        half = (draws < 12).mean(1)
        interval = np.percentile(np.minimum(half, 1 - half), [2.5, 97.5])
        np.testing.assert_allclose(z["interval"][:, 1], [interval, interval])
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["strict"], True)

    def test_invalid_ordinary_or_misaligned_twins(self):
        truth, route = _sample()
        route[1, 768, 1] = 0
        with self.assertRaises(AssertionError):
            evaluate(truth, {"route": route, "permit": route >= 0})
        route[1, 768, 1] = -1
        truth["account"][1] ^= 1
        with self.assertRaises(AssertionError):
            evaluate(truth, {"route": route, "permit": route >= 0})


if __name__ == "__main__":
    unittest.main()
