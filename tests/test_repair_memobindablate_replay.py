"""Synthetic independent score verification for the role and endpoint controls."""

import unittest

import numpy as np
from rtm_repair_memobindablate_methods import ablate
from rtm_repair_memobindablate_replay import check


def fixture():
    rng = np.random.default_rng(303)

    def capture():
        return {
            "Query": rng.normal(2, size=(512, 6)).astype(np.float32),
            "Mean": rng.normal(size=(512, 2, 6)).astype(np.float32),
            "End": rng.normal(size=(512, 2, 6)).astype(np.float32),
        }

    train, test = capture(), capture()
    labels = rng.choice([-1, 1], size=(512, 2))
    src, dest = rng.permutation(512) % 2, rng.permutation(512) % 2
    # An exactly identical endpoint pair has an exactly zero contrast.
    test["End"][7, 0] = test["End"][7, 1]
    observed = ablate(train, labels, test, src, dest)

    def baseline(a, b):
        rows = np.concatenate((a, b)).astype(float)
        rows /= np.linalg.norm(rows, axis=1)[:, None]
        rows -= rows[:512].mean(axis=0)
        x = rows[:512]
        w = np.linalg.solve(x.T @ x + 0.01 * np.eye(6), x.T @ labels.prod(axis=1))
        return rows[512:] @ w

    suffix = baseline(train["Query"], test["Query"])
    end = baseline(train["End"][:, 1], test["End"][:, 1])
    return train, labels, test, src, dest, observed, suffix, end


class TestBindAblateReplay(unittest.TestCase):
    def test_all_six_scores(self):
        args = fixture()
        rebuilt = check(*args)
        self.assertEqual(set(rebuilt), set(args[5]))
        for key, value in rebuilt.items():
            np.testing.assert_allclose(value, args[5][key], atol=1e-9, rtol=0)
            self.assertEqual(value.dtype, np.float64)

    def test_baselines_and_all_control_scores_are_checked(self):
        args = list(fixture())
        for key in args[5]:
            bad = args[5][key].copy()
            bad.flat[0] += 1e-5
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args[:5], dict(args[5], **{key: bad}), *args[6:])
        for i in (6, 7):
            bad = args.copy()
            bad[i] = -bad[i]
            with self.subTest(i=i), self.assertRaises(AssertionError):
                check(*bad)

    def test_sign_is_checked_below_tolerance(self):
        args = fixture()
        args[5]["end"][7, 1] = 1e-13
        with self.assertRaises(AssertionError):
            check(*args)

    def test_rejects_corruption(self):
        original = list(fixture())
        for i, bad in (
            (0, dict(original[0], Query=np.zeros((512, 6)))),
            (1, original[1] * 2),
            (2, dict(original[2], Mean=np.full((512, 2, 6), np.nan))),
            (3, np.zeros(512, int)),
            (4, original[4] + 1),
            (6, original[6][:1]),
            (7, np.full(512, np.inf)),
        ):
            args = original.copy()
            args[i] = bad
            with self.subTest(i=i), self.assertRaises(ValueError):
                check(*args)
