"""Synthetic one-state ridge and integer-threshold replay."""

import unittest

import numpy as np
import rtm_repair_memodayonestate_verify as verify


def synthetic():
    rng = np.random.default_rng(39)

    def offers(size):
        a = rng.integers(8, size=(64, size))
        b = (a + rng.integers(1, 8, size=a.shape)) % 8
        return np.stack([a, b], axis=-1)

    def directions(pairs):
        return np.eye(8)[pairs[..., 0]] - np.eye(8)[pairs[..., 1]]

    train, future = offers(16), offers(4)
    choice = np.arange(64) % 2
    y = directions(train)
    x = directions(future)
    mean = np.arange(24, dtype=float).reshape(3, 8)
    train_hidden = np.stack([y * 0, y, -y, y, -y], axis=1) + mean[[0, 1, 1, 2, 2], None]
    hidden = np.stack([x * 0, x, -x, x, -x, x, x], axis=1)
    hidden[:, 6] *= (1 - 2 * choice)[:, None, None]
    hidden[:, 5] = -hidden[:, 6]
    hidden += mean[[0, 1, 1, 2, 2, 1, 1], None]
    both = np.concatenate([y, -y]).reshape(-1, 8)
    features = both / np.sqrt(2)
    w = np.linalg.solve(features.T @ features + 0.01 * np.eye(8), features.T @ both)
    weights = np.stack([np.zeros_like(w), w, w])
    scores = np.zeros_like(hidden)
    scores[:, 3] = x
    scores[:, 4] = -x
    raw = {"trainHidden": train_hidden, "hidden": hidden, "scores": scores}
    return raw, train, future, mean, weights


class OneStateVerify(unittest.TestCase):
    def test_optimum_native_and_joint(self):
        args = synthetic()
        pred, native, contrast, error = verify.replay(*args)
        self.assertLess(error.max(), 1e-10)
        future = args[2]
        np.testing.assert_array_equal(pred[:, 0], future.min(-1))
        np.testing.assert_array_equal(pred[:, 1:3], future.transpose(0, 2, 1))
        np.testing.assert_array_equal(native[:, 1], future.min(-1))
        np.testing.assert_array_equal(contrast[:, 1], pred[:, 1:3])
        choice = np.arange(64) % 2
        target = future[np.arange(64), :, choice]
        arithmetic = (np.arange(64) % 8 * 5 + np.arange(64) // 8) % 8
        math = np.zeros((64, 7, 8))
        math[np.arange(64), 1 + choice, arithmetic] = 2
        result = verify.outcomes(
            pred, native, contrast, future, choice, target, math, arithmetic
        )
        np.testing.assert_array_equal(result["joint"], [0, 256, 256, 0, 0, 256, 0, 256])
        np.testing.assert_array_equal(result["byGroup"][1], 64)
        np.testing.assert_array_equal(result["arithmeticHits"], [8, 64, 8])
        self.assertTrue(result["passed"])
        self.assertFalse(result["directWin"])
        self.assertEqual(result["hits"][8], 256)
        pred[17, 5, 0] = pred[17, 6, 0]
        result = verify.outcomes(
            pred, native, contrast, future, choice, target, math, arithmetic
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["damagedMatch"], 255)
        self.assertEqual(result["restoredMatch"], 256)

    def test_reject_parameter_and_label_mutations(self):
        args = synthetic()
        args[4][1, 0, 3] += 1e-3
        with self.assertRaisesRegex(ValueError, "normal equations"):
            verify.replay(*args)
        args = synthetic()
        args[3][2, 0] += 1
        with self.assertRaises(AssertionError):
            verify.replay(*args)
        args = synthetic()
        args[1][3, 4] = args[1][3, 4, ::-1].copy()
        with self.assertRaisesRegex(ValueError, "normal equations"):
            verify.replay(*args)
        args = synthetic()
        args[4][0, 1, 0] = 1e-14
        with self.assertRaisesRegex(AssertionError, "off solution"):
            verify.replay(*args)

    def test_integer_gate(self):
        def passed(a=231, j=206, improve=13, lag=5, drop=1, hits=182, restored=256):
            return verify._gate(
                [[0, 0], [a, 231]],
                [0, j, j + lag, 0, j - improve],
                [0, hits, 0, 0, 182],
                [64, 64 - drop, 0],
                256,
                restored,
            )

        self.assertTrue(passed())
        self.assertTrue(passed(j=205))
        for changes in (
            {"a": 230},
            {"j": 204},
            {"improve": 12},
            {"lag": 6},
            {"drop": 2},
            {"hits": 181},
            {"restored": 255},
        ):
            self.assertFalse(passed(**changes), changes)

    def test_source_and_group_boundaries(self):
        args = synthetic()
        pred, native, contrast, _ = verify.replay(*args)
        future = args[2]
        pred[16:32, 2] = pred[16:32, 1]
        choice = np.arange(64) % 2
        target = future[np.arange(64), :, 1 - choice]
        arithmetic = (np.arange(64) % 8 * 5 + np.arange(64) // 8) % 8
        result = verify.outcomes(
            pred,
            native,
            contrast,
            future,
            choice,
            target,
            np.zeros((64, 7, 8)),
            arithmetic,
        )
        np.testing.assert_array_equal(result["byGroup"][1], [64, 0, 64, 64])
        self.assertEqual(result["hits"][8], 0)
        self.assertEqual(result["hits"][1], 32)
        np.testing.assert_array_equal(result["instructed"][1], [256, 192])


if __name__ == "__main__":
    unittest.main()
