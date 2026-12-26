"""Synthetic checks of slot identity, order repetitions and method rotations."""

import unittest

import numpy as np
from rtm_repair_memodaycycle_design import design


def _pairs():
    pairs = np.random.default_rng(80).permutation(256).reshape(128, 2)
    swap = np.empty(256, dtype=np.int64)
    swap[pairs] = pairs[:, ::-1]
    return swap


class CycleDesignTest(unittest.TestCase):
    def test_slot_reconstruction(self):
        swap = _pairs()
        out = design(swap)
        self.assertEqual(set(out), {"notice", "orders", "slot", "plan"})
        for key in ("notice", "orders", "slot"):
            self.assertEqual(out[key].shape, (8, 128))
            self.assertEqual(out[key].dtype, np.int64)
        rows = np.tile(np.arange(128), (8, 1))
        for key in ("slot", "orders"):
            np.testing.assert_array_equal(np.sort(out[key], axis=1), rows)
        self.assertEqual(len(np.unique(out["slot"], axis=0)), 8)

        # Undo row shuffling with scatter, independently for every pass.
        by_slot = np.empty_like(out["notice"])
        order = np.empty_like(out["orders"])
        np.put_along_axis(by_slot, out["slot"], out["notice"], axis=1)
        np.put_along_axis(order, out["slot"], out["orders"], axis=1)
        np.testing.assert_array_equal(np.sort(by_slot[::4].ravel()), np.arange(256))
        np.testing.assert_array_equal(swap[by_slot[:4]], by_slot[4:])
        np.testing.assert_array_equal(by_slot, np.repeat(by_slot[::4], 4, axis=0))
        np.testing.assert_array_equal(order[:4], order[4:])
        self.assertTrue(np.all(order[0] // 4 != order[1] // 4))
        np.testing.assert_array_equal(order[1], order[2])
        np.testing.assert_array_equal(order[1], order[3])

    def test_orientation_and_schedule(self):
        swap = _pairs()
        out = design(swap)
        for key, v in design(swap.copy()).items():
            np.testing.assert_array_equal(out[key], v)
        first = out["notice"][0, np.argsort(out["slot"][0])]
        lower = np.minimum(first, swap[first])
        np.testing.assert_array_equal(lower, np.flatnonzero(np.arange(256) < swap))
        bits = np.random.default_rng(869501).integers(2, size=128)
        np.testing.assert_array_equal(first != lower, bits)
        self.assertEqual(out["plan"].shape, (128, 4))
        blocks = out["plan"].reshape(32, 4, 4)
        self.assertTrue((np.sort(blocks, axis=2) == np.arange(4)).all())
        self.assertTrue((np.sort(blocks, axis=1) == np.arange(4)[:, None]).all())

    def test_reject_bad_pairs(self):
        swaps = _pairs()
        for invalid in (
            swaps[:-1],
            swaps.reshape(128, 2),
            swaps.astype(float),
            np.arange(256),
            np.roll(np.arange(256), 1),
            swaps + 1,
            swaps - 1,
        ):
            with self.assertRaises(ValueError):
                design(invalid)
