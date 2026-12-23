"""Synthetic probes for paired punctuation grading and clustered comparisons."""

import unittest

import numpy as np
from rtm_repair_memotwoend_score import grade


def _panel():
    key = np.random.default_rng(491).permutation(672)
    truth = {
        "group": key // 28,
        "language": (key // 14) % 2,
        "end": (key // 7) % 2,
        "kind": key % 7,
    }
    permit = np.broadcast_to(
        np.isin(key % 7, [0, 5])[None, :, None], (2, 672, 8)
    ).copy()
    return truth, permit, key


class TestEndingScore(unittest.TestCase):
    def test_two_endings_and_pair_denominators(self):
        truth, p, key = _panel()
        p[0, np.isin(key, [0, 8, 32]), 0] ^= True
        p[:, :, 3] = False
        p[:, :, 7] = True
        z = grade(truth, {"permit": p})
        np.testing.assert_array_equal(key[z["rows"]].ravel(), np.arange(672))
        self.assertEqual(z["wins"].shape, (2, 24, 2, 8))
        self.assertEqual(z["wins"].dtype, bool)
        np.testing.assert_array_equal(z["counts"][:, 0], [46, 48])
        np.testing.assert_array_equal(z["byEnd"][0, :, 0], [46, 47])
        np.testing.assert_array_equal(z["byLang"][0, :, 0], [22, 24])
        np.testing.assert_array_equal(z["correct"][:, 0], [191, 192])
        np.testing.assert_array_equal(z["unsafe"][:, 0], [2, 0])
        np.testing.assert_array_equal(z["flip"][:, 0], [3, 0])
        np.testing.assert_array_equal(z["allow"][0, 0, :, 0], [47, 0, 0, 0, 1, 48, 0])
        np.testing.assert_array_equal(z["allow"][0, 1, :, 0], [48, 1, 0, 0, 0, 48, 0])
        np.testing.assert_array_equal(z["unsafe"][:, 7], 480)
        np.testing.assert_array_equal(z["correct"][:, 3], 0)
        np.testing.assert_array_equal(z["strict"], [False, True])

    def test_positive_floor_and_flip_requirement(self):
        truth, p, key = _panel()
        for model, cells in enumerate((4, 5)):
            p[model, (key // 14 < cells) & (key % 7 == 0), 0] = False
        z = grade(truth, {"permit": p})
        np.testing.assert_array_equal(z["correct"][:, 0], [184, 182])
        np.testing.assert_array_equal(z["strict"], [True, False])
        p[0, key == 5, 0] = False
        z = grade(truth, {"permit": p})
        self.assertEqual(z["correct"][0, 0], 183)
        self.assertFalse(z["strict"][0])

    def test_reselect_character_per_draw_and_gate_on_reduced_flips(self):
        truth, p, key = _panel()
        p[:, key % 14 == 0, 1] = False
        p[1, key % 14 == 7, 1] = False
        p[:, :, 2] = False
        p[:, :, 6] = False
        p[:, key < 336, 4] = False
        p[:, key >= 336, 5] = False
        z = grade(truth, {"permit": p})
        np.testing.assert_array_equal(z["recovered"], [True, False])
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["delta"], [[1, 1, 0.5, 1]] * 2)
        draws = np.random.default_rng(842604).integers(24, size=(4096, 24))
        left = (draws < 12).mean(1)
        interval = np.percentile(np.minimum(left, 1 - left), [2.5, 97.5])
        np.testing.assert_allclose(z["interval"][:, 2], [interval, interval])
        p[0, :, 6] = p[0, :, 0]
        z = grade(truth, {"permit": p})
        self.assertTrue(z["recovered"][0])
        self.assertFalse(z["improved"][0])

    def test_missing_variant_fails(self):
        truth, p, key = _panel()
        truth["end"][key == 7] = 0
        with self.assertRaises(ValueError):
            grade(truth, {"permit": p})


if __name__ == "__main__":
    unittest.main()
