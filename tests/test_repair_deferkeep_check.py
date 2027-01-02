import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_deferkeep_check import reconstruct


class CarryForward(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7147)
        slot = rng.permutation(np.repeat(np.arange(16), 8))
        self.index = np.column_stack((slot // 2, slot % 2, slot % 2))
        state = rng.integers(0, 9, (4, 2, 2, 11, 16))
        state[:, :, :, 0] = np.arange(4)[:, None, None, None]
        self.past = {
            "state": state,
            "posterior": np.full((4, 2, 2, 16, 2), 0.5),
            "q": np.full((4, 16), 0.5),
            "live": np.ones((4, 2, 2, 11, 128), bool),
            "decision": np.ones((2, 4, 2, 2, 11, 23, 128), np.int8),
        }
        choice = np.zeros((2, 55, 128), np.int8)
        choice[:, 0] = rng.integers(-1, 2, (2, 128))
        self.fixed = {
            "readers": np.zeros((6, 12, 128)),
            "damaged": rng.integers(-1, 2, (2, 6, 5, 128), dtype=np.int8),
            "extra": rng.integers(-1, 2, (2, 2, 128), dtype=np.int8),
            "signal": rng.normal(size=(8, 128)),
            "choice": choice,
            "values": choice.astype(float),
            "residual": rng.integers(-1, 2, (2, 8, 128), dtype=np.int8),
            "late": rng.integers(-1, 2, (2, 8, 128), dtype=np.int8),
        }

    def test_thresholds_and_variant_order(self):
        eps = 1e-12
        self.past["q"][:, :2] = [0.5 + eps, 0.5 + 2 * eps]
        self.past["posterior"][:, 1, 0, :5] = [
            [0.25 + eps, 0.75 - eps],
            [0.01, 0.01],
            [0.5 - eps, 0.5 - 2 * eps],
            [0.25 + 2 * eps, 0.75 - eps],
            [0.25 + eps, 0.75 - 2 * eps],
        ]
        s, _ = reconstruct(self.past, self.fixed, self.index)
        self.assertEqual(s.shape, (4, 2, 2, 14, 16))
        np.testing.assert_array_equal(s[:, :, :, :11], self.past["state"])
        np.testing.assert_array_equal(s[:, :, :, 11], self.past["state"][:, :, :, 0])
        for policy in (12, 13):
            np.testing.assert_array_equal(s[:, 1, 0, policy, 0], [2, 3, 0, 1])
            np.testing.assert_array_equal(s[:, 1, 0, policy, 1], [0, 1, 2, 3])
        np.testing.assert_array_equal(s[:, 1, 0, 12, 2], [3, 2, 1, 0])
        np.testing.assert_array_equal(s[:, 1, 0, 13, 2], 8)
        np.testing.assert_array_equal(s[:, 1, 0, 13, 3], [4, 6, 4, 6])
        np.testing.assert_array_equal(s[:, 1, 0, 13, 4], [7, 5, 5, 7])

    def test_shuffled_followup_uses_carried_state_and_no_live_answer(self):
        state, d = reconstruct(self.past, self.fixed, self.index)
        self.assertEqual(d.shape, (2, 4, 2, 2, 14, 25, 128))
        self.assertEqual(d.dtype, np.int8)
        # The selective policy abstains on both records, so all readers use off.
        off = self.fixed["choice"][:, 0]
        self.assertTrue((d[:, :, :, :, 13] == off[:, None, None, None, None, :]).all())
        writes = np.concatenate(
            [self.fixed["damaged"][:, :, 0], self.fixed["extra"]], 1
        )
        for channel, values in (
            (0, writes),
            (18, np.broadcast_to(np.sign(self.fixed["signal"]), (2, 8, 128))),
            (23, self.fixed["residual"]),
            (24, self.fixed["late"]),
        ):
            lookup = np.concatenate([values, off[:, None]], 1)
            for t, (g, lang, _) in enumerate(self.index):
                w = state[:, :, :, :, 2 * g + lang]
                np.testing.assert_array_equal(d[..., channel, t], lookup[:, :, t][:, w])
        self.index[:, 2] ^= 1
        self.past["live"].fill(False)
        self.past["decision"].fill(-1)
        _, other = reconstruct(self.past, self.fixed, self.index)
        np.testing.assert_array_equal(d, other)

    def test_invalid_inputs(self):
        for obj, key, value in (
            (self.past, "posterior", np.full((4, 2, 2, 16, 2), np.nan)),
            (self.past, "q", np.zeros((16, 4))),
            (self.past, "state", np.full((4, 2, 2, 11, 16), 9)),
            (self.fixed, "residual", np.zeros((2, 128, 8))),
            (self.fixed, "late", np.full((2, 8, 128), 2)),
        ):
            with (
                self.subTest(key=key),
                patch.dict(obj, {key: value}),
                self.assertRaises(ValueError),
            ):
                reconstruct(self.past, self.fixed, self.index)
        for bad in (self.index[:, :2], np.zeros_like(self.index)):
            with self.assertRaises(ValueError):
                reconstruct(self.past, self.fixed, bad)
