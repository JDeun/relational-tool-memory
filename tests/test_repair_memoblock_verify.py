"""Synthetic prompts for the two pre-edit gate checks."""

import unittest

import numpy as np
import rtm_repair_memoblock_verify as verify


def padded(tokens):
    lengths = 1 + np.arange(len(tokens)) % 3
    ids = np.full((len(tokens), 3), -1, dtype=np.int32)
    for row, n, token in zip(ids, lengths, tokens, strict=True):
        row[:n] = 42
        row[n - 1] = token
    return ids, lengths


def capture():
    # The two reference directions are centered around the y axis only
    # when the individual vectors are normalized before forming their mean.
    reference = np.tile([[3.0, 4.0], [-30.0, 40.0]], (12, 1))
    stress = np.tile([0.0, 2.0], (48, 1))
    stress[[0, 24]] = [3.0, 0.0]
    stress[[5, 29]] = [1.0, 1.0]
    main = np.tile([0.0, 1.0], (1024, 1))
    last = np.full(1280, 91)
    for i, (_, _, m, k, _, rev) in enumerate(np.ndindex(32, 2, 2, 2, 2, 2)):
        if m == k:
            main[i] = [1.0, 0.0]
            last[i] = 42 if rev else 91
    tail = np.full(48, 91)
    tail[:3] = 42
    tail[24:31] = 17
    stress_ids, stress_lengths = padded(tail)
    ids, lens = padded(last)
    base = np.arange(48)
    altered = np.tile(base, (3, 1))
    altered[0, [0, 24]] += 1
    altered[1, [4, 27]] += 1
    return {
        "referenceH": reference,
        "stressH": stress,
        "h": main,
        "neutral": ids,
        "tokens": lens,
        "stressIds": stress_ids,
        "stressLength": stress_lengths,
        "baseIds": base,
        "alteredIds": altered,
        "tvBlocks": np.tile([0.1, 0.14], (3, 48, 1)),
        "klBlocks": np.tile([-0.01, 0.37], (3, 48, 1)),
    }


def fixture():
    d = {}
    for name in verify.src.MODELS:
        d[name + "_anchor"] = np.array([1.0, 0.0])
        d[name + "_endings"] = np.array([17, 42])
    return d, [capture(), capture()]


class MemoBlockVerify(unittest.TestCase):
    def test_prompts_and_metrics(self):
        d, raw = fixture()
        z = verify.decisions(d, raw)
        np.testing.assert_array_equal(np.flatnonzero(z["open"][0, 2]), [0, 24])
        np.testing.assert_array_equal(
            np.flatnonzero(z["open"][0, 1]), [0, 1, 2, 24, 25, 26, 27, 28, 29, 30]
        )
        expected = np.full((2, 3, 2, 2), 0.8)
        expected[0, 2, 1, 1] = 0.795
        expected[1, 2, 1, 1] = 0.7949
        admitted = np.array([[[24, 24], [3, 7], [1, 1]]] * 2)
        y = {
            "expected": expected,
            "admitted": admitted,
            "tv": admitted * 0.01,
            "kl": admitted * 0.015,
            "flips": np.array([[[2, 2], [1, 2], [1, 1]]] * 2),
            "retained": np.array([[1.0, 0.5, 1.0]] * 2),
            "protected": np.array([True, False]),
        }
        verify.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            verify.verify(d, raw, dict(z, open=~z["open"]), y)
        with self.assertRaises(AssertionError):
            verify.verify(d, raw, z, dict(y, protected=~y["protected"]))

    def test_independent_display_retention(self):
        d, raw = fixture()
        z = verify.decisions(d, raw)
        expected = np.full((2, 3, 2, 2), 0.75)
        for model, miss in enumerate((25, 26)):
            indices = np.flatnonzero(z["tool"][model, 2])[:miss]
            raw[model]["h"][indices] = [1, 1]
        scores = verify.recount(raw, verify.decisions(d, raw), expected)
        np.testing.assert_array_equal(scores["retained"][:, 2], [487 / 512, 486 / 512])
        np.testing.assert_array_equal(scores["protected"], [True, False])

    def test_group_specific_safeguards(self):
        d, raw = fixture()
        z = verify.decisions(d, raw)
        expected = np.full((2, 3, 2, 2), 0.75)
        # Hiding an extra case in a different group cannot compensate
        # for two flips in the first group or an inadequate format gain.
        raw[0]["alteredIds"][2, 0] += 1
        z["open"][1, 1, 30] = False
        self.assertFalse(verify.recount(raw, z, expected)["protected"].any())
        d, raw = fixture()
        z = verify.decisions(d, raw)
        raw[0]["tvBlocks"][:, 1:24] = 0
        raw[1]["tvBlocks"][0, 24, 1] += 0.001
        self.assertFalse(verify.recount(raw, z, expected)["protected"].any())
        z["open"][:, 2] = False
        scores = verify.recount(raw, z, expected)
        np.testing.assert_array_equal(scores["protected"], True)
        np.testing.assert_array_equal(scores["tv"][:, 2], 0)

    def test_malformed_inputs(self):
        for key in ("h", "referenceH", "stressH", "stressLength", "tokens"):
            d, raw = fixture()
            raw[0][key][0] = 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.decisions(d, raw)
        d, raw = fixture()
        raw[0]["klBlocks"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            verify.recount(raw, verify.decisions(d, raw), np.full((2, 3, 2, 2), 0.5))
