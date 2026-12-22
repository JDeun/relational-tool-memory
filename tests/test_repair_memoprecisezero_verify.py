"""Synthetic checks of the exact key counts and paired diagnostic in R7890."""

import unittest

import numpy as np
import rtm_repair_memoprecisezero_verify as verifier


def _inputs():
    keys = np.zeros((64, 2, 2, 2, 2, 3, 57))
    votes = np.ones((2, 64, 2, 2, 2, 17), dtype=np.int8)
    for i in range(256):
        tool, order, t = i // 4, (i // 2) % 2, i % 2
        key = keys[tool, order, t, t, 0]
        # Old collisions are rows 0..4 (3:2) and 5..8 (2:2).
        # The new keys leave just 5..7 (1:2) in conflict.
        # Rows 9 and 11 repeat a key but agree on the answer.
        if 1 <= i <= 4:
            key[0, 19] = 1 + t
        if i >= 5:
            key[2, 18] = 5 if i <= 8 else 9 if i == 11 else i
        if i == 8:
            key[2, 56] = 1e-18
        keys[tool, order, t, t, 1] = -key
        target = 1 if t == 0 else -1
        votes[0, tool, order, t, t] = [1, -1, 0, target] + [-target] * 13
    votes[1] = -votes[0]
    correct = np.zeros((2, 2, 17))
    correct[0, 0, :4] = [3, 2, 2.5, 5]
    correct[0, 1, :4] = [125, 126, 125.5, 251]
    correct[1] = np.array([[5], [251]]) - correct[0]

    # Twelve true version-zero cases and six version-one cases.
    index = []
    logits = np.zeros((36, 13, 2))
    for i in range(18):
        t = int(i % 3 == 1)
        start = 16 * (3 * i + 1) + 8 * (i % 2) + 6 * t
        index.extend((start, start + 1))
        logits[2 * i, :, 0] = 1
        logits[2 * i, 0, 0] = 2e-12
        logits[2 * i, 1, 0] = np.nextafter(2e-12, np.inf)
        logits[2 * i + 1, 2, 0] = 3
        logits[2 * i, 3, 0] = 1 - 2 * t
    logits[1, 4, 0] = 1
    diagnostic = np.full((2, 13), 12.0)
    diagnostic[0, :5] = [9, 12, 6, 18, 11.5]
    diagnostic[1] = 18 - diagnostic[0]
    perm = np.random.default_rng(7890).permutation(36)
    d = {"testKey": keys, "diagIndex": np.array(index)[perm]}
    norm = np.zeros(36)
    norm[:11] = np.nextafter(0.0, 1.0)
    raw = (
        {"diagLogits": logits[perm], "diagNorm": norm[perm]},
        {"diagLogits": logits[perm, :, ::-1], "diagNorm": np.ones(36)},
    )
    y = {
        "ceilings": np.array([[5, 9, 252], [1, 3, 255]]),
        "correct": correct,
        "diagnostic": diagnostic,
        "written": np.array([11, 36]),
    }
    return d, raw, {"vote": votes}, y


class TestMemoprecisezero(unittest.TestCase):
    def test_exact_recount(self):
        d, raw, z, y = _inputs()
        result = verifier.verify(d, raw, z, y)
        for key in y:
            np.testing.assert_array_equal(result[key], y[key])

    def test_changed_counts(self):
        d, raw, z, y = _inputs()
        for key in y:
            changed = y[key].copy()
            changed.flat[-1] += 1
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                verifier.verify(d, raw, z, {**y, key: changed})

    def test_invalid_diagnostics(self):
        d, raw, z, y = _inputs()
        for value in (d["diagIndex"][1], 2, 1024):
            index = d["diagIndex"].copy()
            index[0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                verifier.verify({**d, "diagIndex": index}, raw, z, y)
        for key in ("diagLogits", "diagNorm"):
            changed = raw[1][key].copy()
            changed.flat[0] = np.nan
            with self.subTest(key=key), self.assertRaises(ValueError):
                verifier.verify(d, (raw[0], {**raw[1], key: changed}), z, y)

    def test_invalid_vote(self):
        d, raw, z, y = _inputs()
        z["vote"].flat[0] = -2
        with self.assertRaises(ValueError):
            verifier.verify(d, raw, z, y)
