import unittest

import numpy as np
from rtm_repair_memostillscale_fit import fit


def _panel():
    rng = np.random.default_rng(8368)
    group = rng.permutation(np.arange(128) % 16)
    labels = rng.integers(8, size=128)
    train = rng.normal(size=(128, 9)).astype(np.float32)
    clauses = np.array(
        ["ab" + "c" * (i % 4) + "a" + chr(44032 + g % 8) for i, g in enumerate(group)]
    )
    return train, clauses, labels, group


def _unit(x):
    norm = np.sqrt((x**2).sum(axis=1))
    return x / np.where(norm, norm, 1)[:, None]


class StillScaleFitTests(unittest.TestCase):
    def test_fold_local_features_primal_and_log_loss(self):
        train, clauses, labels, groups = _panel()
        result = fit(train, clauses, labels, groups)
        oof = result["oof"]
        self.assertEqual(oof.shape, (128, 3, 8))
        self.assertEqual(oof.dtype, np.float64)
        grams = [
            [s[i : i + n] for n in range(2, 5) for i in range(len(s) - n + 1)]
            for s in clauses
        ]
        for k in range(8):
            held = groups % 8 == k
            h = _unit(train.astype(float))
            h = _unit(h - h[~held].mean(0))
            vocabulary = sorted(set().union(*(grams[i] for i in np.flatnonzero(~held))))
            c = _unit(np.array([[row.count(g) for g in vocabulary] for row in grams]))
            for j, x in enumerate((np.hstack((h, c)) / np.sqrt(2), h, c)):
                a = x[~held]
                y = np.eye(8)[labels[~held]]
                coef = np.linalg.solve(a.T @ a + 0.1 * np.eye(a.shape[1]), a.T @ y)
                np.testing.assert_allclose(
                    oof[held, j], x[held] @ coef, rtol=0, atol=1e-11
                )
        loss = []
        for scale in np.arange(0.5, 32.5, 0.5):
            logits = oof * scale
            nll = (
                np.logaddexp.reduce(logits, axis=2) - logits[np.arange(128), :, labels]
            )
            loss.append(nll.mean(axis=0))
        np.testing.assert_allclose(result["loss"], np.array(loss).T, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(
            result["scale"], (np.argmin(loss, axis=0) + 1) / 2
        )

    def test_both_languages_excluded_from_fitting(self):
        train, clauses, labels, groups = _panel()
        before = fit(train, clauses, labels, groups)
        held = groups % 8 == 3
        labels[held] = (labels[held] + 1) % 8
        train[groups == 11] *= -1
        clauses[groups == 11] = "xyxy"
        after = fit(train, clauses, labels, groups)
        np.testing.assert_allclose(
            before["oof"][groups == 3], after["oof"][groups == 3], atol=1e-12, rtol=0
        )
        self.assertFalse(np.allclose(before["oof"][~held], after["oof"][~held]))

    def test_zero_features_choose_smallest_scale(self):
        train, _, labels, groups = _panel()
        z = fit(np.zeros_like(train), [""] * 128, labels, groups)
        np.testing.assert_array_equal(z["oof"], 0)
        np.testing.assert_allclose(z["loss"], np.log(8))
        np.testing.assert_array_equal(z["scale"], [0.5, 0.5, 0.5])

    def test_invalid_panel(self):
        train, clauses, labels, groups = _panel()
        for args in (
            (train, clauses, labels, groups % 8),
            (train, clauses, labels + 8, groups),
            (train, clauses[:127], labels, groups),
            (train.astype(float), clauses, labels, groups),
        ):
            with self.assertRaises(ValueError):
                fit(*args)
