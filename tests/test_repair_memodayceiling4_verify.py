"""Synthetic checks of fixed-policy and per-request finite ceilings."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayceiling4_verify as verify


def fixture():
    reports = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (64, 1, 1))
    source = np.arange(64) % 2
    target = reports[np.arange(64), :, source]
    truth = {"source": source, "truth": reports, "target": target}
    pred = np.tile(1 - target, (2, 7, 1, 1))
    change = np.tile(1 - target, (2, 4, 1, 1))
    # Three single-request specialists, then a flip solving two of those requests.
    for j in range(3):
        pred[0, 3 + j, :, j] = target[:, j]
    change[0, 1, :, 1:3] = target[:, 1:3]
    change[0, 0, :, 0] = target[:, 0]
    pred[0, 1, :58, 3] = target[:58, 3]
    # Only the fourth action ever succeeds for the second model.
    change[1, 1, :, 3] = target[:, 3]
    pred[1, 1, :59, 0] = target[:59, 0]
    return {"pred": pred, "intervention": change}, truth


def expected():
    return {
        "policyCap": np.array([[64, 128], [0, 64]]),
        "requestCap": np.array([[192, 192], [0, 64]]),
        "room": np.array([[True, True], [False, False]]),
        "directHits": np.array([58, 59]),
        "missed": np.array([64, 192]),
        "rescued": np.array([58, 59]),
        "sensitivity": np.array([[128, 64], [0, 64]]),
    }


def report(row):
    lock, truth = fixture()
    pins = {8913: "panel", 8917: "decisions", 8925: "totals"}
    with (
        patch.object(verify.thin, "read", side_effect={8917: lock}.__getitem__),
        patch.object(verify.thin, "labels", return_value=truth),
        patch.object(verify.data, "PINS", pins),
        patch.object(verify.data, "read", side_effect={8925: row}.__getitem__),
    ):
        return verify.report()


class CeilingFourTest(unittest.TestCase):
    def test_success_bits_and_policy_errors_at_six_hit_boundary(self):
        meta, out = report(expected())
        self.assertEqual(meta["run"], 8926)
        self.assertEqual(meta["sources"], ["panel", "decisions", "totals"])
        np.testing.assert_array_equal(out["reproduced"], [True, True])
        np.testing.assert_array_equal(
            out["successMask"],
            np.repeat(np.array([[1, 10, 12, 0], [0, 0, 0, 8]])[:, None], 64, axis=1),
        )
        np.testing.assert_array_equal(
            out["unavoidable"],
            np.repeat(np.array([[3, 2], [4, 3]])[:, :, None], 64, axis=2),
        )

    def test_random_success_combinations_against_enumerated_options(self):
        lock, truth = fixture()
        rng = np.random.default_rng(18)
        for a in lock.values():
            a[:] = rng.integers(2, size=a.shape)
        lock["intervention"][:, 0] = lock["pred"][:, 3]
        out, masks, errors = verify.recount(lock, truth)
        self.assertEqual(set(masks.flat), set(range(16)))
        options = np.concatenate(
            (lock["pred"][:, 3:6], lock["intervention"][:, 1:2]), axis=1
        )
        for k in (3, 4):
            correct = options[:, :k] == truth["target"]
            best = correct.sum(axis=3).max(axis=1)
            np.testing.assert_array_equal(out["policyCap"][:, k - 3], best.sum(axis=1))
            np.testing.assert_array_equal(errors[:, k - 3], 4 - best)
            np.testing.assert_array_equal(
                out["requestCap"][:, k - 3], correct.any(axis=1).sum(axis=(1, 2))
            )

    def test_every_recorded_field_is_checked(self):
        for key in expected():
            row = expected()
            row[key].flat[0] = 1 - int(row[key].flat[0])
            with self.subTest(key=key), self.assertRaises(AssertionError):
                report(row)
        with self.assertRaises(ValueError):
            report({**expected(), "extra": np.array(0)})
        bad = expected()
        bad["room"] = bad["room"].astype(np.int64)
        with self.assertRaises(AssertionError):
            report(bad)

    def test_invalid_binary_or_inconsistent_target(self):
        lock, truth = fixture()
        lock["pred"][0, 3, 1, 0] = 2
        with self.assertRaises(ValueError):
            verify.recount(lock, truth)
        lock, truth = fixture()
        truth["target"][1, 1] ^= 1
        with self.assertRaises(AssertionError):
            verify.recount(lock, truth)
