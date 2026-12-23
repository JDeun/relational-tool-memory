"""Probe queue ties, unqueried alternatives, and timing mismatches."""

import unittest

import numpy as np
import rtm_repair_memodayselect_policy as policy
from rtm_repair_memodayselect_recount import check


def panel():
    rng = np.random.default_rng(9423)
    signs = np.tile([1, -1, -1, 1], 32)
    pairs = np.stack((np.arange(32) % 8, (np.arange(32) + 3) % 8), axis=1)
    raw = {
        k: rng.normal(size=(384, 16)).astype(np.float32)
        for k in ("single_h", "single_final", "h", "final")
    }
    for key in ("single", "dual"):
        raw[key] = rng.normal(size=(3, 7, 256)).astype(np.float32)
    raw["single"][:, :, :8] = 0
    raw["single"][:, :, 8:16] = [-1, 1, -1, 1, 2, -2, 2, 2]
    raw["off"] = rng.normal(size=(2, 256, 8))
    raw["values"] = rng.normal(size=(3, 256, 8, 8))
    first, second = policy.readers(raw, signs)
    day, mask = policy.decisions(first, second, raw["off"], raw["values"], pairs)
    order = np.random.default_rng(858404).permutation(np.tile(np.arange(32), 8))
    raw["timedOrder"] = order.reshape(32, 8)
    raw["selected"] = mask[:, 0].copy()
    raw["timedPred"] = np.stack(
        [day[0, k, np.arange(256), order].reshape(32, 8) for k in (0, 10, 17, 21)],
        axis=1,
    )
    raw["timedMask"] = np.stack(
        [mask[0, k].reshape(32, 8) for k in (0, 10, 17, 21)], axis=1
    )
    return raw, pairs, signs


class Recount(unittest.TestCase):
    def compare(self, raw, pairs, signs):
        out = check(raw, pairs, signs)
        a, b = policy.readers(raw, signs)
        day, mask = policy.decisions(a, b, raw["off"], raw["values"], pairs)
        for k, arr in (("single", a), ("dual", b)):
            np.testing.assert_allclose(out[k], arr, rtol=1e-10, atol=1e-10)
        for k, arr in (
            ("prediction", day),
            ("mask", mask),
            ("mismatch", policy.parity(raw, day, mask)),
        ):
            np.testing.assert_array_equal(out[k], arr, strict=True)
        return out

    def test_ties_and_nonidentity_write(self):
        out = self.compare(*panel())
        np.testing.assert_array_equal(out["mismatch"], np.zeros((2, 4)))
        for arm, rows in [(0, [0, 1, 8, 9]), (15, [0, 1, 12, 13]), (20, [0, 1, 8, 9])]:
            self.assertEqual(out["mask"][0, arm, :16].nonzero()[0].tolist(), rows)
        self.assertFalse(
            np.array_equal(out["prediction"][:, 0], out["prediction"][:, 14])
        )

    def test_unselected_dual_is_hidden(self):
        raw, pairs, signs = panel()
        before = self.compare(raw, pairs, signs)
        for arm, index in ((0, 0), (10, 2), (18, 5), (19, 1)):
            raw["dual"][:, index][~before["mask"][:, arm]] *= -1
        after = self.compare(raw, pairs, signs)
        np.testing.assert_array_equal(before["mask"], after["mask"])
        for arm in (0, 10, 14, 18, 19):
            np.testing.assert_array_equal(
                before["prediction"][:, arm], after["prediction"][:, arm]
            )
        self.assertTrue(
            (before["prediction"][:, 17] != after["prediction"][:, 17]).any()
        )

    def test_timed_changes_and_corrupt_masks(self):
        raw, pairs, signs = panel()
        raw["timedMask"][2, 0, 7] ^= True
        raw["timedPred"][1, 1, 0] ^= 1
        out = self.compare(raw, pairs, signs)
        np.testing.assert_array_equal(out["mismatch"], [[0, 1, 0, 0], [1, 0, 0, 0]])
        raw["selected"][1, 0] ^= True
        with self.assertRaises(AssertionError):
            check(raw, pairs, signs)
        raw["selected"][1, 0] ^= True
        raw["timedOrder"][0, 1] ^= 1
        with self.assertRaises(AssertionError):
            check(raw, pairs, signs)
