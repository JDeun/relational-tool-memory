"""Synthetic receipt and information-boundary checks for R8140."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memooriginuse_data as data
from rtm_repair_memoorigin_filter import infer


def fixture():
    keys = np.zeros((1536, 8), np.int64)
    pair, state, order, _ = np.indices((32, 4, 2, 2)).reshape(4, -1)
    old = np.column_stack((pair % 2, pair // 2 % 2))
    now = old ^ np.column_stack((state // 2, state % 2))
    receipts = np.stack((old, now), axis=2)
    receipts[order == 1] = receipts[order == 1, ::-1]
    keys[512:, 4:] = np.tile(receipts.reshape(512, 4), (2, 1))
    keys[:, 1:3] = 1
    return keys


class TestOriginUseData(unittest.TestCase):
    def test_public_prefix_and_budget(self):
        seed = 2498
        shared, latent, flags, errors, changes = data.env(seed)
        self.assertEqual(flags.shape, (1024, 8, 10))
        self.assertEqual(errors.shape, flags.shape)
        self.assertTrue((latent[shared == 1] == latent[shared == 1, :1]).all())
        with patch.object(data, "infer", wraps=infer) as spy:
            out = data.sample(fixture(), seed)
        self.assertEqual(
            set(out),
            {
                "flag",
                "errors",
                "current",
                "obs",
                "pre",
                "paths",
                "choice",
                "review",
                "posterior",
            },
        )
        self.assertEqual(spy.call_count, 2)
        np.testing.assert_array_equal(out["flag"], flags[..., :8])
        np.testing.assert_array_equal(out["errors"], errors[..., :8])
        np.testing.assert_array_equal(out["current"], flags[..., 8:])
        np.testing.assert_array_equal(out["obs"], changes ^ errors[..., 8:])
        self.assertEqual(out["posterior"].shape, (2, 1024, 8, 6, 4))
        np.testing.assert_allclose(out["posterior"].sum(-1), 1.0, atol=1e-14, rtol=0)
        for field in ("choice", "review", "pre", "paths"):
            self.assertEqual(out[field].shape, (2, 1024, 8, 6))
            self.assertEqual(out[field].dtype, np.int64)
        for i, k in enumerate((4, 8)):
            calibration, mistakes, current, obs, callback = spy.call_args_list[i].args
            self.assertTrue(callable(callback))
            np.testing.assert_array_equal(calibration, flags[..., :k])
            np.testing.assert_array_equal(mistakes, errors[..., :k])
            np.testing.assert_array_equal(current, out["current"])
            np.testing.assert_array_equal(obs, out["obs"])
            selected = np.take_along_axis(changes, out["choice"][i], axis=2)
            np.testing.assert_array_equal(out["review"][i], selected)
            np.testing.assert_array_equal(
                (out["paths"][i] >> (1 - out["choice"][i])) & 1, selected
            )
        # Methods assuming a flat or fixed orientation ignore calibration data.
        np.testing.assert_array_equal(
            out["posterior"][0, ..., 4:, :], out["posterior"][1, ..., 4:, :]
        )

    def test_extra_history_is_hidden_from_four_record_arm(self):
        seed = 7482
        keys = fixture()
        base = data.sample(keys, seed)
        edited = data.env(seed)
        edited[3][..., 4:8] ^= 1
        with patch.object(data, "env", return_value=edited):
            revised = data.sample(keys, seed)
        for field in ("pre", "paths", "choice", "review", "posterior"):
            np.testing.assert_array_equal(base[field][0], revised[field][0])
        self.assertTrue((base["posterior"][1] != revised["posterior"][1]).any())

    def test_hidden_changes_are_revealed_only_after_choice(self):
        seed = 7734
        keys = fixture()
        base = data.sample(keys, seed)
        edited = data.env(seed)
        edited[4][:] ^= 1
        edited[3][..., 8:] ^= 1
        with patch.object(data, "env", return_value=edited):
            revised = data.sample(keys, seed)
        for field in ("flag", "errors", "current", "obs", "posterior", "choice", "pre"):
            np.testing.assert_array_equal(base[field], revised[field])
        np.testing.assert_array_equal(1 - base["review"], revised["review"])

    def test_bad_keys_and_mismatched_widths(self):
        with self.assertRaises(ValueError):
            data.sample(fixture()[:-1], 31)
        broken = fixture()
        broken[512:1024, 5] ^= 1
        with self.assertRaises(AssertionError):
            data.sample(broken, 31)
        _, _, flags, errors, _ = data.env(42)
        for a, b in ((4, 8), (8, 4), (6, 6)):
            with self.subTest(width=(a, b)), self.assertRaises(ValueError):
                infer(
                    flags[..., :a],
                    errors[..., :b],
                    flags[..., 8:],
                    errors[..., 8:],
                    None,
                )
