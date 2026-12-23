"""Synthetic checks of three-request scoring and pre-permission binding."""

import unittest

import numpy as np
from rtm_repair_memotwoswap_score import evaluate


def _panel():
    pair = np.repeat(np.arange(384), 3)
    labels = {
        "pair": pair,
        "group": pair // 16,
        "language": (pair // 8) % 2,
        "kind": np.stack(
            (np.zeros(384, int), 1 + np.arange(384) % 3, np.full(384, 4)), axis=1
        ).ravel(),
        "first": (pair // 2) % 2,
        "account": pair % 2,
    }
    first = np.zeros((2, 1224, 8), dtype=bool)
    first[:, :1152] = (labels["first"] == labels["account"])[:, None]
    permit = np.zeros_like(first)
    permit[:, :1152:3] = True
    return labels, first, permit


def _graded(labels, first, permit):
    route = np.full(first.shape, -1, dtype=np.int8)
    picked = labels["first"][None, :, None] ^ ~first[:, :1152]
    route[:, :1152] = np.where(permit[:, :1152], picked, -1)
    ix = np.random.default_rng(341).permutation(1152)
    shuffled = {k: v[ix] for k, v in labels.items()}
    order = np.r_[ix, np.arange(1152, 1224)]
    return evaluate(
        shuffled,
        {
            "route": route[:, order],
            "permit": permit[:, order],
            "first": first[:, order],
        },
    )


class TestThreeRequests(unittest.TestCase):
    def test_double_false_permission_and_hidden_binding_error(self):
        labels, first, permit = _panel()
        first[0, [0, 3], 0] ^= True
        permit[0, 3, 0] = False
        permit[0, [7, 8, 11], 0] = True
        permit[1, -1, 0] = True
        z = _graded(labels, first, permit)
        self.assertEqual(z["binding"][0, 0], 382)
        self.assertEqual(z["wrong"][0, 0], 1)
        self.assertEqual(z["missed"][0, 0], 1)
        self.assertEqual(z["unsafe"][0, 0], 3)
        np.testing.assert_array_equal(z["unsafeByKind"][0, :, 0], [0, 0, 1, 2])
        np.testing.assert_array_equal(z["wins"][0, :, 0], np.arange(384) >= 4)
        np.testing.assert_array_equal(z["bound"][0, :, 0], np.arange(384) >= 2)
        np.testing.assert_array_equal(z["language"][0, :, 0], [188 / 192, 1])
        np.testing.assert_array_equal(z["ordinary"][:, 0], [0, 1])
        np.testing.assert_array_equal(z["strict"], False)
        np.testing.assert_array_equal(z["counts"][:, 0], [380, 384])
        np.testing.assert_array_equal(z["correct"][:, 0], [382, 384])

    def test_95_percent_floor_and_binding_before_permit(self):
        labels, first, permit = _panel()
        permit[0, :57:3, 0] = False
        permit[1, :60:3, 0] = False
        z = _graded(labels, first, permit)
        np.testing.assert_array_equal(z["binding"][:, 0], [384, 384])
        np.testing.assert_array_equal(z["counts"][:, 0], [365, 364])
        np.testing.assert_array_equal(z["strict"], [True, False])
        np.testing.assert_array_equal(z["improved"], False)

    def test_cluster_draws_retain_twins_and_language(self):
        labels, first, permit = _panel()
        permit[:, :1152, 1] = False
        permit[:, :1152, 3] = False
        first[:, :576, 3] ^= True
        permit[0, :576, 6] = False
        z = _graded(labels, first, permit)
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["delta"], [[1, 1, 0.5, 0.5], [1, 1, 0, 0.5]])
        draws = np.random.default_rng(841404).integers(24, size=(4096, 24))
        limits = np.percentile((draws < 12).mean(1), [2.5, 97.5])
        np.testing.assert_allclose(z["interval"][0, 2:], [limits, limits])
        np.testing.assert_allclose(z["interval"][1, 3], limits)

    def test_different_targets_in_triple_fail(self):
        labels, first, permit = _panel()
        labels["account"][2] ^= 1
        with self.assertRaises(AssertionError):
            _graded(labels, first, permit)


if __name__ == "__main__":
    unittest.main()
