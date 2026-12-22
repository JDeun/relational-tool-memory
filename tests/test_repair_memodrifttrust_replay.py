"""Synthetic checks for delayed correction and the seven trust policies."""

import unittest

import numpy as np
from rtm_repair_memodrifttrust_filter import infer
from rtm_repair_memodrifttrust_replay import replay


def _records():
    rng = np.random.default_rng(192)
    initial = rng.integers(4, size=(2, 128))
    obs, flag = rng.integers(2, size=(2, 2, 128, 24))
    obs[..., 0] = 1
    flag[..., 0] = 0
    review = np.full_like(obs, -1)
    review[..., ::6] = rng.integers(2, size=(2, 128, 4))
    return {"initial": initial, "obs": obs, "flag": flag, "review": review}


class TrustReplayTest(unittest.TestCase):
    def test_first_decision_and_rejection(self):
        raw = _records()
        h = {**raw, **infer(**raw)}
        result = replay(h)
        self.assertFalse(np.shares_memory(result, h["paths"]))
        np.testing.assert_array_equal(h["belief"][:, :, 0], 0.5)
        np.testing.assert_array_equal(
            h["posterior"][0, 0, 0], np.array([1, 1, 3, 3]) / 8
        )
        np.testing.assert_array_equal(result[:, :, 0, :6], 2)
        mask = 2 - np.arange(24) % 2
        forced = (result[..., 5] & mask) > 0
        np.testing.assert_array_equal(forced, raw["obs"])
        self.assertTrue(((result[..., 0] & mask) != (result[..., 5] & mask)).any())

    def test_review_arrives_after_action(self):
        raw = _records()
        changed = raw["review"].copy()
        changed[..., 12] ^= 1
        alt = {**raw, "review": changed}
        a = {**raw, **infer(**raw)}
        b = {**alt, **infer(**alt)}
        x, y = replay(a), replay(b)
        for key in ("paths", "belief", "posterior"):
            np.testing.assert_array_equal(a[key][:, :, :13], b[key][:, :, :13])
        np.testing.assert_array_equal(x[..., 4], y[..., 4])
        np.testing.assert_array_equal(a["belief"][..., 2], b["belief"][..., 2])
        np.testing.assert_array_equal(x[:, :, 13, 6] ^ y[:, :, 13, 6], 2)
        self.assertTrue((a["belief"][:, :, 13, 0] != b["belief"][:, :, 13, 0]).any())

    def test_reject_malformed_or_corrupt(self):
        raw = _records()
        h = {**raw, **infer(**raw)}
        for key in ("paths", "belief", "posterior"):
            bad = h[key].copy()
            bad.flat[0] = 0
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                replay({**h, key: bad})
        for t, value in ((0, -1), (1, 1)):
            bad = h["review"].copy()
            bad[0, 0, t] = value
            with self.assertRaisesRegex(ValueError, "review timing"):
                replay({**h, "review": bad})
        with self.assertRaisesRegex(ValueError, "flag"):
            replay({**h, "flag": h["flag"].astype(float)})
