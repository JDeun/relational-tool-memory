"""R7821. Factorized evidence, integer audit counts and transfer controls."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memofieldshift_verify as v
from test_repair_memofieldaudit_verify import _inputs
from test_repair_memofieldaudit_verify import _oracle as prior_oracle


def _factorized(i, j):
    q = np.linspace(0.5, 1.0, 21)
    old = (q**i) * ((1 - q) ** (8 - i))
    recent = (q**j) * ((1 - q) ** (4 - j))
    stable = old * recent
    evidence = stable.mean()
    alternate = old.mean() * recent.mean()
    shared = q @ stable / stable.sum()
    split = q @ recent / recent.sum()
    return (
        (shared * evidence + split * alternate) / (evidence + alternate),
        shared,
        split,
    )


def _binomial(n, k, d):
    return [comb(n, i) * k**i * (d - k) ** (n - i) / d**n for i in range(n + 1)]


def _table():
    table = np.zeros((2, 5, 2, 5, 8))
    for i, j in np.ndindex(9, 5):
        mixture, shared, split = _factorized(i, j)
        quality = np.array(
            [
                mixture,
                (i + j + 1) / 14,
                (j + 1) / 6,
                1.0,
                (i + 1) / 10,
                shared,
                split,
                int(j >= 3),
            ]
        )
        for change in range(2):
            accepted = np.zeros((5, 8))
            for k, mass in enumerate(_binomial(12, change, 4)):
                phat = min(0.5, (k + 1) / 14)
                threshold = 0.5 + (0.5 - phat) * np.arange(5)[:, None] / 4
                accepted += mass * (quality + 5e-13 >= threshold)
            for col, num in enumerate(range(11, 20, 2)):
                for regime, old in enumerate((num, 30 - num)):
                    weight = _binomial(8, old, 20)[i] * _binomial(4, num, 20)[j]
                    table[regime, :, change, col] += weight * accepted
    return table


class TestFieldShiftVerify(unittest.TestCase):
    def test_factorized_model_evidence(self):
        for i, j in np.ndindex(9, 5):
            np.testing.assert_allclose(
                v._posterior(i, j), _factorized(i, j), rtol=0, atol=1e-14
            )
        mix, shared, split = v._posterior(8, 0)
        self.assertGreater(abs(mix - (shared + split) / 2), 0.001)
        self.assertEqual(split, v._posterior(0, 0)[2])

    def test_all_history_combinations_and_previous_controls(self):
        x = _inputs()
        accept, y = v.reconstruct(x)
        key = np.minimum(4, 4 * abs(x["margins"])).astype(int)
        np.testing.assert_allclose(accept, _table()[:, key], atol=1e-13, rtol=0)
        z, old = prior_oracle(x)
        np.testing.assert_allclose(
            accept[0, ..., 1], z["accept"][..., 0], atol=1e-14, rtol=0
        )
        for metric in y:
            np.testing.assert_allclose(
                y[metric][0, ..., 1, :], old[metric][..., 0, :], atol=1e-13, rtol=0
            )
            for b in (0, 1):
                np.testing.assert_allclose(
                    y[metric][b, ..., 3, :], old[metric][..., 1, :], atol=1e-13, rtol=0
                )
        result = v.verify(x, {"accept": accept}, y)
        self.assertEqual(result["groups"].shape, (2, 2, 16, 2, 5, 3, 8, 5))
        self.assertEqual(result["summary"].shape, (2, 2, 3, 8, 5))

    def test_only_old_quality_reverses(self):
        x = _inputs()
        accept, y = v.reconstruct(x)
        for k in (2, 3, 6, 7):
            np.testing.assert_allclose(
                accept[0, ..., k], accept[1, ..., k], atol=1e-14, rtol=0
            )
            np.testing.assert_allclose(
                y["groups"][0, ..., k, :], y["groups"][1, ..., k, :], atol=1e-14, rtol=0
            )
        np.testing.assert_allclose(
            accept[0, ..., 4], accept[1, ..., ::-1, 4], atol=1e-14, rtol=0
        )
        self.assertGreater(abs(accept[0, ..., 0] - accept[1, ..., 0]).max(), 0.01)
        for j, q in enumerate((0.55, 0.65, 0.75, 0.85, 0.95)):
            np.testing.assert_allclose(
                accept[..., j, 7], 4 * q**3 * (1 - q) + q**4, atol=1e-14, rtol=0
            )

    def test_changed_regime_and_score_rejected(self):
        x = _inputs()
        accept, y = v.reconstruct(x)
        with self.assertRaises(AssertionError):
            v.verify(x, {"accept": accept[::-1]}, y)
        with self.assertRaises(AssertionError):
            v.verify(x, {"accept": accept}, dict(y, summary=y["summary"] + 0.001))
        x["order"][0, 0, 0, 0, 0, 0] = 2
        with self.assertRaises(AssertionError):
            v.reconstruct(x)
