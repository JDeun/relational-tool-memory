"""Synthetic paired roles with an independent primal fit on dense features."""

import unittest

import numpy as np
from rtm_repair_memodaysubject_reference import contrast


def unit(rows):
    return np.array(
        [row / np.sqrt(row @ row) if row.any() else row for row in rows], dtype=float
    )


def grams(lines):
    padded = [" " + " ".join(s.casefold().split()) + " " for s in lines]
    vocabulary = sorted(
        {
            s[i:j]
            for s in padded
            for i in range(len(s))
            for j in range(i + 2, min(len(s), i + 4) + 1)
        }
    )
    return unit(
        np.array(
            [
                [sum(s.startswith(g, i) for i in range(len(s))) for g in vocabulary]
                for s in padded
            ],
            dtype=float,
        )
    )


def primal(rows, swap, y, half=False):
    x = unit(rows - rows[swap])
    keep = np.arange(128) < swap[:128] if half else np.ones(128, dtype=bool)
    a = x[:128][keep]
    scores = []
    for penalty in (1.0, 0.01):
        # Opposite orientations contribute identical squared errors.
        reg = np.sqrt(penalty / (2 if half else 1)) * np.eye(x.shape[1])
        system = np.vstack((a, reg))
        b = np.concatenate((y[keep], np.zeros(x.shape[1])))
        coef = np.linalg.lstsq(system, b, rcond=None)[0]
        scores.append(x[128:] @ coef)
    return scores


class SubjectReferenceTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(938)
        train = np.array(["ß Y ", " y SS", "가  나", "나\n가"] * 32)
        test = np.array(
            ["ss Y", "y ss", "가 나?", "나 가?", "Y ß §", "ss y §", "a", "A"] * 32
        )
        a, b = rng.permutation(128), rng.permutation(256)
        self.left = a.argsort()[a ^ 1]
        self.right = b.argsort()[b ^ 1]
        self.train, self.test = train[a], test[b]
        self.y = np.where(a % 2 == 0, 1, -1)
        x = rng.normal(size=(2, 384, 4)).astype(np.float32)
        x[1, :128] = 4.0
        x[0, 128:] += 1.5
        x[:, 128 + self.right[0]] = x[:, 128]
        self.raw = {"train": x[:, :128], "test": x[:, 128:]}

    def run_fit(self, **overrides):
        args = {
            "train": self.train,
            "test": self.test,
            "raw": self.raw,
            "swap_train": self.left,
            "swap_test": self.right,
            "y": self.y,
        }
        return contrast(**{**args, **overrides})

    def test_primal_full_and_half_sample(self):
        x = np.concatenate((self.raw["train"], self.raw["test"]), axis=1).astype(float)
        layers = [unit(layer - layer[:128].mean(axis=0)) for layer in x]
        hidden = np.column_stack(layers) / np.sqrt(2)
        text = grams([*self.train, *self.test])
        swap = np.r_[self.left, self.right + 128]
        actual = self.run_fit()
        self.assertEqual(actual.shape, (4, 256))
        self.assertEqual(actual.dtype, np.float64)
        for half in (False, True):
            expected = np.vstack(
                [primal(z, swap, self.y, half) for z in (text, hidden)]
            )
            np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=1e-10)
        np.testing.assert_array_equal(self.raw["train"], x[:, :128])
        np.testing.assert_array_equal(self.raw["test"], x[:, 128:])
        np.testing.assert_allclose(actual, -actual[:, self.right], atol=1e-13)
        np.testing.assert_array_equal(actual[:2, np.isin(self.test, ["a", "A"])], 0.0)
        np.testing.assert_array_equal(actual[2:, 0], 0.0)
        self.assertTrue((np.max(abs(actual), axis=1) > 0.1).all())

    def test_other_test_pairs_do_not_affect_predictions(self):
        old = self.run_fit()
        untouched = np.arange(256) != 0
        untouched[self.right[0]] = False
        changed = np.asarray(self.test, dtype=object)
        changed[~untouched] = ["new unseen grams only", "a different unseen pair"]
        test = self.raw["test"].copy()
        test[:, ~untouched] = 1e6
        got = self.run_fit(test=changed, raw={**self.raw, "test": test})
        np.testing.assert_allclose(got[:, untouched], old[:, untouched], atol=1e-12)

    def test_invalid_pairings_or_roles(self):
        for bad in (
            self.left[:-1],
            self.left.astype(float),
            np.arange(128),
            np.roll(np.arange(128), 3),
            self.left + 1,
            self.left - 1,
        ):
            with self.assertRaises(ValueError):
                self.run_fit(swap_train=bad)
        with self.assertRaises(ValueError):
            self.run_fit(swap_test=self.right[:-1])
        for y in (
            self.y[:-1],
            self.y[:, None],
            self.y * 2,
            self.y.astype(bool),
            np.ones(128),
        ):
            with self.assertRaises(ValueError):
                self.run_fit(y=y)

    def test_invalid_features(self):
        for bad in (self.train[:-1], [""] * 128, [1] * 128):
            with self.assertRaises(ValueError):
                self.run_fit(train=bad)
        z = self.raw["test"]
        for bad in (z[0], z[:, :-1], z[..., :3], z.astype(int), z + np.inf):
            with self.assertRaises(ValueError):
                self.run_fit(raw={**self.raw, "test": bad})
