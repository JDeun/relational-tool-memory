"""Synthetic receipt-only R8110 replay checks."""

import unittest

import numpy as np
from rtm_repair_memodriftprobe_filter import simulate
from rtm_repair_memodriftprobe_replay import replay


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.initial = np.arange(128) % 4
        replies = np.random.default_rng(109).integers(2, size=(2, 128, 24))
        replies[:, :, 0] = 1
        self.h = simulate(self.initial, lambda j, t, _: replies[j, :, t])

    def test_known_first_two_steps_and_later_choices(self):
        out = replay(self.initial, self.h)
        self.assertEqual(set(out), set(self.h) - {"obs"})
        for name, got in out.items():
            self.assertFalse(np.shares_memory(got, self.h[name]))
        np.testing.assert_array_equal(out["choice"][..., 0], 0)
        np.testing.assert_array_equal(out["prior"][:, :, 0], 1 / 4)
        np.testing.assert_array_equal(out["value"][:, :, 0], 7 / 16)
        np.testing.assert_array_equal(
            out["posterior"][0, 0, 0], np.array([1, 1, 7, 7]) / 16
        )
        np.testing.assert_array_equal(
            out["paths"][0, :4, 0],
            [[0, 2, 0, 2], [1, 3, 0, 2], [2, 2, 0, 2], [3, 3, 0, 2]],
        )
        # On a persistent cause with both masks following it, two XORs cancel.
        # Otherwise the second state is uniform conditional on the first receipt.
        q = (3 / 4) ** 2 * (7 / 8)
        np.testing.assert_array_equal(
            out["prior"][1, :4, 1], np.eye(4) * q + (1 - q) / 4
        )
        np.testing.assert_array_equal(out["choice"][1, :, 1], 1)
        self.assertTrue((out["choice"][0] != out["choice"][1]).any())

    def test_reject_corrupt_protocol(self):
        for name in self.h:
            with self.subTest(name=name):
                bad = self.h[name].copy()
                if bad.dtype.kind == "f":
                    bad.flat[-1] *= 0.95
                else:
                    bad.flat[-1] ^= 1
                with self.assertRaisesRegex(
                    AssertionError, "choice|paths|posterior|prior|value"
                ):
                    replay(self.initial, {**self.h, name: bad})

    def test_input_contract(self):
        with self.assertRaises(ValueError):
            replay(self.initial[:64], self.h)
        for name, bad in (
            ("choice", self.h["choice"].astype(float)),
            ("obs", np.full((2, 128, 24), 2)),
            ("paths", self.h["paths"][0]),
            ("prior", self.h["prior"].astype(np.float32)),
            ("posterior", np.full((2, 128, 24, 4), np.nan)),
            ("value", self.h["value"][:, :, :-1]),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                replay(self.initial, {**self.h, name: bad})
