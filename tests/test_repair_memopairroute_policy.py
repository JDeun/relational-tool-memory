"""Synthetic arm routing checks for the matched-language repeat of R8266."""

import unittest

import numpy as np
from rtm_repair_memopairroute_policy import _paths, decode


def _captures():
    rng = np.random.default_rng(553)
    raw = rng.integers(-1, 2, size=(1024, 2, 15, 2)).astype(np.float32)
    for arm in (8, 13, 14):
        raw[:, 1, arm] = raw[:, 0, arm]
    blank = rng.integers(2, size=(2, 128, 8, 24)).astype(bool)
    reported = rng.integers(-1, 2, size=(2, 128, 2, 8, 24)).astype(float)
    return raw, blank, reported


class PairRouteTest(unittest.TestCase):
    def test_raw_branch_layout(self):
        raw, blank, reported = _captures()
        past, current = _paths(raw, blank, reported)
        self.assertEqual(past.shape, (2, 128, 8, 26))
        self.assertEqual(current.shape, (2, 128, 2, 8, 26))
        eq = np.testing.assert_array_equal
        eq(past[..., 2:], blank)
        eq(current[..., 2:], reported > 0)
        # Resolve the 15 capture columns independently of the policy's name lookup.
        for e, bit in np.ndindex(2, 2):
            for reader, arm in enumerate((11 + e, 8)):
                a = raw[:, bit, arm]
                eq(current[e, :, bit, :, reader], (a[:, 1] > a[:, 0]).reshape(128, 8))
            for reader, arm in enumerate((13 + e, 8)):
                a = raw[:, bit, arm]
                eq(past[e, ..., reader], (a[:, 1] > a[:, 0]).reshape(128, 8))
        raw[:, :, [*range(8), 9, 10]] *= -1
        a, b = _paths(raw, blank, reported)
        eq(a, past)
        eq(b, current)

    def test_no_reply_must_be_invariant(self):
        raw, blank, reported = _captures()
        for j in (8, 13, 14):
            changed = raw.copy()
            changed[7, 1, j, 0] += 3
            with self.assertRaises(AssertionError):
                _paths(changed, blank, reported)

    def test_original_bank_and_selected_state(self):
        rng = np.random.default_rng(827801)
        state = rng.random((256, 8)).argsort(-1)
        a, b = rng.integers(2, size=(2, 256, 8))
        bits = np.stack((a, a ^ ((state >> 1) & 1), b, b ^ (state & 1), state >> 2), -1)
        main = (state >> 1) & 1
        partner = state & 1
        axes = np.stack((state >> 2, main, partner, (main == partner).astype(int)))
        train = (
            axes[np.arange(128) // 2 % 4, np.arange(128)]
            ^ (np.arange(128) % 2)[:, None]
        )
        # Orthogonal training records, with every evaluation request identical
        # to training record 0. Quantity is then the nearest signed rule.
        emb = np.concatenate((np.eye(128), np.eye(128)[[0] * 128]))
        raw, _, _ = _captures()
        x = {
            "emb": emb,
            "staleIndex": np.zeros(128, int),
            "choice": np.zeros(256, int),
            "logits": raw,
        }
        d = {"bits": bits, "train": train}
        result = decode(d, x)
        eq = np.testing.assert_array_equal
        eq(result["audit"], True)
        eq(result["stored"][0], False)
        eq(result["stored"][1], True)
        eq(result["past"][0, ..., 3], state[128:] >= 4)
        eq(result["past"][1, ..., 3], state[128:] < 4)
        at = (state[128:] == 0).argmax(1)
        for e, reply in np.ndindex(2, 2):
            eq(result["current"][e, np.arange(128), reply, at, 3], reply)
