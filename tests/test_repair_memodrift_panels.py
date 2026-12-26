"""Cross-check the published counts against the original inference captures."""

import unittest

import numpy as np
from test_repair_memofield_results import get


class DriftPanels(unittest.TestCase):
    def test_intervention(self):
        y = get(8107)
        for i in range(2):
            x = get(8105 + i)
            logits = x["logits"]
            np.testing.assert_array_equal(logits[:, 0], logits[:, -1])
            delta = np.subtract(logits[..., 6], logits[..., 5], dtype=float)
            for j, (original, swapped) in enumerate(((0, 1), (2, 2), (3, 4), (6, 7))):
                other = (
                    delta[:, swapped]
                    if original != 2
                    else delta[np.arange(512) ^ 12, 2]
                )
                scores = (delta[:, original] - other).reshape(32, 4, 2, 2).sum(2)
                np.testing.assert_array_equal(scores, y["neural"][i, ..., j])
        z = get(8108)
        np.testing.assert_array_equal(
            z["counts"][:, [0, 4, 17]], [[14, 0, 30], [19, 13, 31]]
        )
        np.testing.assert_array_equal(z["counts"][:, 9:].max(1), 31)
        np.testing.assert_array_equal(
            z["accuracy"][:, :, 0] * 128, [[128, 90], [128, 102]]
        )

    def test_budget(self):
        h, z = get(8110), get(8111)
        self.assertEqual(h["choice"].size, 6144)
        self.assertTrue(z["improved"].all())
        np.testing.assert_array_equal(z["ignored"], 0)
        np.testing.assert_allclose(
            z["rate"][:, :, 3, 0] * 3072, [[1190, 1417], [1241, 1535]]
        )
        x = get(8114)
        np.testing.assert_array_equal(x["state"] * 1024, [603, 665, 668, 660, 623])
        self.assertFalse(x["improved"])

    def test_correct_reuse(self):
        h, z = get(8116), get(8117)
        mask = h["review"] >= 0
        self.assertFalse(mask[..., 1::2].any())
        self.assertTrue((mask.sum(-1) == 4).all())
        bits = (h["paths"][..., 0] >> (1 - np.arange(24) % 2)) & 1
        skip = bits != h["obs"]
        eligible = skip[:, :, :-2]
        next_accepted = eligible & ~skip[:, :, 2:]
        np.testing.assert_array_equal(z["ignore"][1], [268, 143, 254, 253])
        self.assertEqual((eligible[1] & mask[1, :, :-2]).sum(), 12)
        self.assertEqual((next_accepted[1] & (z["noise"][1, :, 2:] == 0)).sum(), 199)

    def test_transfer(self):
        y = get(8119)
        z = get(8120)
        np.testing.assert_array_equal(y["table"][..., :19], get(8107)["amount"])
        np.testing.assert_array_equal(y["table"][1, ..., 19], y["table"][1, ..., 17])
        np.testing.assert_array_equal(z["counts"][:, 19], [28, 31])
        active = z["rate"][:, 1]
        np.testing.assert_allclose(
            active[:, [0, 19]] * 3072, [[1366, 1587], [1426, 1648]]
        )
        np.testing.assert_allclose(active[:, 9:19].max(1) * 3072, [1664, 1648])
        self.assertTrue(z["improved"].all())
        self.assertFalse(z["internal"].any())
