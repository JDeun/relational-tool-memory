"""Synthetic bilingual draws and corruption tests for read-before-write metrics."""

import unittest

import numpy as np
from rtm_repair_memoreadfirst_check import check
from rtm_repair_memoreadfirst_metrics import metrics


def _inputs():
    ids = np.arange(128)
    template = ids % 64 % 12
    allow = np.zeros((128, 2, 2), bool)
    allow[:, :, 1] = True
    target = ids % 2
    actions = np.broadcast_to(1 - target[:, None, None], (128, 2, 4)).astype(bool)
    actions[:, :, 0] ^= True
    direct = np.broadcast_to(1 - target[:, None], (128, 11)).astype(bool)
    top = np.zeros((128, 2, 2), int)
    kl = np.zeros((128, 2), float)
    return allow, actions, direct, target, top, kl, template


class ReadFirstCheckTest(unittest.TestCase):
    def test_different_direct_winners_and_denominators(self):
        args = _inputs()
        _, actions, direct, target, _, _, template = args
        left = template < 6
        actions[:, 0, 2] = target
        direct[left, 0] = target[left]
        direct[~left, 10] = target[~left]
        result = check(*args, metrics(*args))
        np.testing.assert_array_equal(result["counts"], [256, 256, 256, 128])
        np.testing.assert_array_equal(
            result["joint"][[0, 1, 2, 3, 4, 14]], [256, 0, 128, 0, 136, 120]
        )
        np.testing.assert_allclose(result["delta"], [1, 0.5, 120 / 256, 1])
        draw = np.random.default_rng(831104).integers(12, size=(4096, 12))
        size = np.where(draw < 4, 12, 10)
        a = np.where(draw < 6, size, 0).sum(1)
        b = size.sum(1) - a
        expected = np.percentile(np.minimum(a, b) / (a + b), [2.5, 97.5])
        np.testing.assert_allclose(result["interval"][2], expected)
        self.assertTrue(result["internal"])
        direct[:, 7] = target
        result = check(*args, metrics(*args))
        self.assertTrue(result["improved"])
        self.assertFalse(result["internal"])

    def test_pair_counts_and_pre_gated_revocations(self):
        args = _inputs()
        allow, _, _, _, top, kl, _ = args
        allow[:12, 0, 0] = True
        allow[12:24, 1, 1] = False
        top[-1, :, 1] = 1
        kl.fill(0.01)
        z = check(*args, metrics(*args))
        np.testing.assert_array_equal(z["counts"], [244, 244, 232, 104])
        self.assertEqual(z["joint"][0], 232)
        self.assertEqual(z["changes"], 2)
        self.assertTrue(z["transfer"])
        self.assertFalse(z["noRead"])
        top[-2, 0, 1] = 1
        self.assertFalse(check(*args, metrics(*args))["transfer"])
        top.fill(0)
        kl[0, 0] += 0.001
        self.assertFalse(check(*args, metrics(*args))["transfer"])
        kl.fill(0)
        allow[:, :, 0] = False
        allow[24, 1, 1] = False
        z = check(*args, metrics(*args))
        self.assertTrue(z["noRead"])
        self.assertFalse(z["transfer"])

    def test_random_order_and_mutations(self):
        rng = np.random.default_rng(3125)
        args = _inputs()
        for a in args[:3]:
            a[:] = rng.integers(2, size=a.shape)
        args[4][:] = rng.integers(256, size=args[4].shape)
        args[5][:] = rng.random(args[5].shape)
        idx = rng.permutation(128)
        args = tuple(x[idx] for x in args)
        z = metrics(*args)
        self.assertEqual(set(check(*args, z)), set(z))
        for key, item in z.items():
            altered = item.copy()
            altered.flat[0] = (
                not item.flat[0] if item.dtype.kind == "b" else item.flat[0] + 1
            )
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args, {**z, key: altered})

    def test_malformed_arrays(self):
        args = _inputs()
        reference = metrics(*args)
        for j, bad in enumerate(
            (
                args[0].astype(int),
                args[1][:, :, :3],
                args[2][:, :1],
                args[3] + 1,
                args[4] - 1,
                args[5] + np.inf,
                args[6] * 0,
            )
        ):
            corrupted = list(args)
            corrupted[j] = bad
            with self.subTest(index=j), self.assertRaises(ValueError):
                check(*corrupted, reference)
