"""Synthetic checks of the gain grid, neutral inputs and tie tolerance."""

import unittest

import numpy as np
from rtm_repair_gainpair_check import rebuild
from test_repair_latepair_check import _synthetic


class GainPairCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _, cls.raw = _synthetic()

    def test_analytic_grid_and_opposite_displays(self):
        # Four one-dimensional kernels with nonzero held-out agreements.
        # History centers for the four sign patterns are ±1.5 and ∓0.5.
        past = np.array([2.0, 1.0, -2.0, -1.0])
        query = np.array([0.375, 0.25, -0.125, -0.25])
        data = self.data | {
            "gram": np.tile(np.outer(past, past), (16, 4, 1, 1)),
            "cross": np.tile(np.outer(query, past), (128, 1, 1)),
        }
        markers = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], np.float32)
        hidden = np.empty((128, 2, 5, 2), np.float32)
        hidden[:, :, :4] = markers[data["order"] % 4][:, None]
        hidden[:, :, 4] = [[3, 4], [12, 5]]
        logits = np.zeros_like(self.raw["logits"], dtype=float)
        logits[0] = [[3, 2], [0, -1]]
        logits[0, :, 1, 1] += np.linspace(-21, 21, 128)
        result = rebuild(data, self.raw | {"hidden": hidden, "logits": logits})
        self.assertEqual(result.shape, (4, 81, 128))
        self.assertEqual(result.dtype, np.int8)
        gains = np.r_[0, 2.0 ** np.arange(-1, 7)]
        for w, center in enumerate((1.5, -1.5, -0.5, 0.5)):
            x = query / center
            y = x * (1 if w < 2 else -1)
            terms = np.r_[x, np.sign(x), y, 0.75 * y]
            d = 2 / (1 + np.exp(-terms @ data["beta"][:16])) - 1
            agreement = (0.7 + 17 / 26) / 2 * (1, -1, 0, 0)[w]
            ed = agreement * (1 - abs(d))
            offsets = np.add.outer(gains * d, gains * ed)
            expected = np.linspace(-21, 21, 128) + offsets[..., None]
            votes = np.where(np.abs(expected) <= 1e-12, 0, np.sign(expected))
            np.testing.assert_array_equal(result[w].reshape(9, 9, 128), votes)

    def test_excludes_post_intervention_and_truth(self):
        reference = rebuild(self.data, self.raw)
        data = self.data | {"index": self.data["index"].copy()}
        data["index"][:, 2] ^= 1
        raw = {key: arr.copy() for key, arr in self.raw.items()}
        raw["logits"][1:] = 123.5
        for key in (
            "drop",
            "agree",
            "episode",
            "late",
            "early",
            "read",
            "strength",
            "marker",
        ):
            raw[key].fill(0)
        np.testing.assert_array_equal(rebuild(data, raw), reference)

    def test_zero_gain_and_ties(self):
        logits = np.zeros_like(self.raw["logits"], dtype=float)
        logits[0, :4, 0, 0] = (1e-12, -1e-12, 1.01e-12, -1.01e-12)
        raw = self.raw | {"logits": logits}
        votes = rebuild(self.data, raw)
        np.testing.assert_array_equal(votes[:, 0, :4], np.tile([0, 0, 1, -1], (4, 1)))
        np.testing.assert_array_equal(votes[:, 0, 4:], 0)

    def test_rejects_missing_and_invalid_neutral_evidence(self):
        for key in ("logits", "labels"):
            with self.assertRaises(ValueError):
                rebuild(self.data, self.raw | {key: self.raw[key][:20]})
        with self.assertRaises(ValueError):
            rebuild(self.data, self.raw | {"hidden": np.zeros_like(self.raw["hidden"])})
