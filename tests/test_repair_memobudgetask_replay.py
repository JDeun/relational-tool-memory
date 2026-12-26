"""Synthetic checks of independent priorities and response-free direct readers."""

import unittest

import numpy as np
from rtm_repair_memobudgetask_replay import replay


def _fixture():
    rng = np.random.default_rng(598)
    profiles = np.array(
        [
            [int(b) for b in rule]
            for rule in (
                "00001111",
                "11110000",
                "00110011",
                "11001100",
                "01010101",
                "10101010",
                "10011001",
                "01100110",
            )
        ]
    )
    state = np.stack([rng.permutation(8) for _ in range(256)])
    bits = rng.integers(2, size=(256, 8, 5))
    bits[..., 4] = state // 4
    bits[..., 1] = bits[..., 0] ^ (state // 2 % 2)
    bits[..., 3] = bits[..., 2] ^ (state % 2)
    labels = rng.permutation(256) % 8
    labels[:128] = np.arange(128) % 8
    answers = profiles[labels[:, None], state]
    d = {"bits": bits, "train": answers[:128]}
    peak = np.zeros((256, 4, 2))
    peak[:128, 0] = 1
    peak[128] = np.log([[10, 2], [3, 9], [1, 2], [5, 6]]) / 32
    peak[129] = np.log([[1, 2], [3, 4], [5, 6], [7, 8]]) / 32
    x = {
        "peak": peak,
        "probe": np.tile([1, 1, -1, -1], (256, 1)),
        "emb": np.eye(8)[labels],
    }
    actions = rng.integers(2, size=(2, 128, 2, 8, 33)).astype(bool)
    actions[:, :, 1, :, 7:9] = actions[:, :, 0, :, 7:9]
    return d, x, {"actions": actions}, answers[128:]


class BudgetReplayTest(unittest.TestCase):
    def test_rank_sign_convention_and_normalization(self):
        d, x, h, _ = _fixture()
        rank = replay(d, x, h, 0)["rank"]
        self.assertEqual(rank.shape, (128, 3))
        self.assertEqual(rank.dtype, np.float64)
        # At the first probe, the yes weights are 2, 9, 1, 5. At the
        # second, they are 2, 4, 5, 7. Each row is normalized as a whole.
        expected = np.tile([0.125, 0.5, 0], (128, 1))
        expected[0] = np.array([9, 17, -1]) / 38
        expected[1] = np.array([7, 18, -1]) / 36
        np.testing.assert_allclose(rank, expected, atol=1e-14, rtol=0)
        x["peak"] += 100
        np.testing.assert_allclose(replay(d, x, h, 1)["rank"], rank, atol=1e-12, rtol=0)

    def test_both_models_and_all_readers(self):
        d, x, h, expected = _fixture()
        for j in range(2):
            table = replay(d, x, h, j)["table"]
            self.assertEqual(table.shape, (128, 3, 8, 26))
            self.assertEqual(table.dtype, np.bool_)
            frozen = h["actions"][j]
            np.testing.assert_array_equal(table[:, 0, :, :2], frozen[:, 0, :, 7:9])
            for i, reader in enumerate([0, *range(8, 33)]):
                np.testing.assert_array_equal(table[:, 1:, :, i], frozen[..., reader])
            # Every rule has sixteen exact training matches. The centered
            # simplex and its uncentered parent identify the same profile.
            for i in range(2, 26):
                np.testing.assert_array_equal(table[:, 0, :, i], expected)

    def test_zero_vectors_and_tie_breaks(self):
        d, x, h, _ = _fixture()
        x["emb"].fill(0)
        table = replay(d, x, h, 0)["table"][:, 0]
        # The first training sentence encodes positive quantity. Hard ties
        # choose the same rule, while all soft averages have zero margin.
        q = d["bits"][128:, :, 4]
        self.assertFalse(table[..., 2].any())
        np.testing.assert_array_equal(table[..., 3], q)
        for k in range(4, 26, 2):
            np.testing.assert_array_equal(table[..., k], q)
            self.assertFalse(table[..., k + 1].any())

    def test_check_disabled_readers_and_capture_shape(self):
        d, x, h, _ = _fixture()
        for k in (7, 8):
            h["actions"][1, 23, 1, 2, k] ^= True
            with self.subTest(k=k), self.assertRaises(AssertionError):
                replay(d, x, h, 1)
            h["actions"][1, 23, 1, 2, k] ^= True
        x["probe"][220, 0] = 0
        with self.assertRaises(ValueError):
            replay(d, x, h, 0)
