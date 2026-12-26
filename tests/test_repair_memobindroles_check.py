"""Independent R8293 metric replay on artificial gates and token outcomes."""

import unittest

import numpy as np
from rtm_repair_memobindroles_check import check
from rtm_repair_memobindroles_metrics import metrics


def panel():
    template = np.arange(128) % 64 % 12
    language = np.arange(128) // 64
    allow = np.zeros((128, 2, 2, 5), bool)
    allow[..., 3] = True
    allow[:, :, 1, :3] = True
    allow[template < 4, :, 0, 1] = True
    allow[language == 1, :, 0, 2] = True
    return [
        allow,
        template,
        language,
        np.zeros((128, 2, 2), bool),
        np.ones((128, 2, 2), bool),
        np.ones(128, int),
        np.zeros((128, 2, 2), int),
        np.zeros((128, 2)),
        np.zeros(120, bool),
        np.zeros((120, 2), int),
        np.zeros(120),
    ]


def verify(args):
    return check(*args, metrics(*args))


class RoleReplayTest(unittest.TestCase):
    def test_variable_sizes_and_paired_languages(self):
        result = verify(panel())
        np.testing.assert_array_equal(result["counts"][0], [256, 256, 256, 128])
        np.testing.assert_array_equal(result["delta"], [48 / 128, 0.5])
        draws = np.random.default_rng(829304).integers(12, size=(4096, 12))
        large = (draws < 4).sum(1)
        weighted = large * 6 / (60 + large)
        np.testing.assert_array_equal(
            result["interval"][0], np.quantile(weighted, (0.025, 0.975))
        )
        np.testing.assert_array_equal(result["interval"][1], [0.5, 0.5])
        self.assertTrue(result["passed"])

    def test_both_orders_and_preservation_limits(self):
        args = panel()
        allow, top, kl, general, ordinary_top, ordinary_kl = (
            args[i] for i in (0, 6, 7, 8, 9, 10)
        )
        allow[0, :, 1, 0] = False
        allow[1, :, 0, 0] = True
        top[..., 1] = 3
        kl.fill(1)
        general[1] = True
        ordinary_top[:, 0] = 9
        ordinary_kl.fill(1.125)
        result = verify(args)
        np.testing.assert_array_equal(result["counts"][0], [254, 254, 252, 126])
        self.assertEqual(result["lost"][0], 2)
        self.assertEqual(result["changes"][0], 2)
        self.assertEqual(result["kl"][0], 2 / 256)
        self.assertEqual(result["generalKL"], 1.125 / 120)
        self.assertTrue(result["passed"])
        general[2] = True
        self.assertFalse(verify(args)["preserved"])
        general[2] = False
        allow[2, 0, 1, 0] = False
        self.assertFalse(verify(args)["preserved"])

    def test_shuffled_panel_and_each_archive_field(self):
        rng = np.random.default_rng(36281)
        args = panel()
        args[0][..., :3] = rng.random((128, 2, 2, 3)) < 0.6
        for i in (3, 4, 5, 6, 8, 9):
            args[i][:] = rng.integers(2, size=args[i].shape)
        for i in (7, 10):
            args[i][:] = rng.random(args[i].shape)
        order = rng.permutation(128)
        for i in range(8):
            args[i] = args[i][order]
        score = metrics(*args)
        check(*args, score)
        for key, arr in score.items():
            with self.subTest(field=key):
                tampered = arr.copy()
                if arr.dtype.kind == "b":
                    tampered.flat[0] = not arr.flat[0]
                else:
                    tampered.flat[0] += 1
                with self.assertRaises(AssertionError):
                    check(*args, {**score, key: tampered})

    def test_reject_mismatched_pairs_or_controls(self):
        for index, bad in (
            (1, np.roll(np.arange(128) % 12, 1)),
            (0, False),
            (7, np.nan),
        ):
            args = panel()
            score = metrics(*args)
            args[index][:] = bad
            with self.assertRaises(ValueError):
                check(*args, score)
