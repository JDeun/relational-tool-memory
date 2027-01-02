"""Synthetic strict-threshold sweeps checked against exhaustive reruns."""

import unittest

import numpy as np
from rtm_repair_memodaycurve_scan import scan


def fixture(seed=8614):
    rng = np.random.default_rng(seed)
    gain = rng.normal(size=(3, 256))
    before, after = rng.random((2, 3, 256, 32)) < 0.5
    links = rng.permutation(256)
    peer = np.empty(256, dtype=np.int64)
    peer[links] = links.reshape(-1, 2)[:, ::-1].ravel()
    return gain, before, after, peer


def exhaustive(gain, before, after, peer):
    order = np.argsort(-gain.reshape(3, 32, 8), axis=-1, kind="stable")
    leaders = (np.argsort(order, axis=-1) < 2).reshape(3, 256)
    levels = np.unique(gain[leaders])[::-1]
    levels = np.append(levels, np.nextafter(levels[-1], -np.inf))
    out = []
    for threshold in levels:
        mask = leaders & (gain > threshold)
        hits = np.where(mask[..., None], after, before)
        out.append((mask.sum(), hits.sum(), (hits & hits[:, peer]).sum() // 2))
    return levels, np.array(out, dtype=np.int64)


class CurveScanTest(unittest.TestCase):
    def test_random_permuted_peers_across_groups_and_seeds(self):
        for tie in (False, True):
            args = fixture()
            if tie:
                args[0][:] = np.round(args[0], 1)
            saved = [v.copy() for v in args]
            levels, counts = scan(*args)
            ref = exhaustive(*args)
            np.testing.assert_array_equal(levels, ref[0], strict=True)
            np.testing.assert_array_equal(counts, ref[1], strict=True)
            self.assertTrue((np.diff(levels) < 0).all())
            self.assertEqual(counts[0, 0], 0)
            self.assertEqual(counts[-1, 0], 192)
            for v, original in zip(args, saved, strict=True):
                np.testing.assert_array_equal(v, original)

    def test_simultaneous_pair_flips_and_stable_arrival(self):
        gain, before, after, _ = fixture()
        peer = np.arange(256, dtype=np.int64) ^ 1
        gain.fill(0.3)
        before.fill(False)
        after.fill(False)
        # With all scores tied, only positions 0 and 1 are eligible per group.
        # One pair gains all orders, one loses them, and one swaps the sole hit.
        after[0, :2] = True
        before[1, :2] = True
        before[2, 0] = True
        after[2, 1] = True
        after[:, 2:8] = True
        levels, counts = scan(gain, before, after, peer)
        np.testing.assert_array_equal(levels, [0.3, np.nextafter(0.3, -np.inf)])
        np.testing.assert_array_equal(counts, [[0, 96, 32], [192, 96, 32]])

    def test_cross_group_peers_at_separate_levels_and_zero(self):
        gain, before, after, _ = fixture()
        peer = np.arange(256, dtype=np.int64) ^ 8
        before.fill(False)
        after.fill(True)
        gain.fill(-7)
        gain[0, 0] = 0.0
        gain[0, 8] = -1.0
        gain[2, 0] = -0.0
        gain[1, :2] = 1
        levels, counts = scan(gain, before, after, peer)
        np.testing.assert_array_equal(
            levels, [1, 0, -1, -7, np.nextafter(-7.0, -np.inf)]
        )
        np.testing.assert_array_equal(
            counts,
            [[0, 0, 0], [2, 64, 0], [4, 128, 0], [5, 160, 32], [192, 6144, 3072]],
        )

    def test_wrong_shapes_types_nonfinite_and_invalid_partners(self):
        gain, before, after, peer = args = fixture()
        broken = peer.copy()
        broken[0] = peer[1]
        invalid = peer.copy()
        invalid[0] = 256
        for idx, value in (
            (0, gain.astype(np.float32)),
            (0, gain[:2]),
            (0, gain * np.nan),
            (1, before.astype(int)),
            (2, after[:, :, :31]),
            (3, peer.astype(np.int32)),
            (3, np.arange(256)),
            (3, broken),
            (3, invalid),
            (3, -peer),
        ):
            with self.subTest(idx=idx), self.assertRaises(ValueError):
                scan(*args[:idx], value, *args[idx + 1 :])
