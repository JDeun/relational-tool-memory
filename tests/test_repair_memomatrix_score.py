"""Synthetic checks for the matched-future SQL forecast score."""

import unittest

import numpy as np
from rtm_repair_memomatrix_score import _compare, evaluate


def fixture(n=12):
    probe = np.arange(n) % 2
    h = np.tile(np.arange(8) % 2, (n, 1))
    day = (np.arange(n)[:, None] + np.arange(4)) % 4
    y = np.repeat(day[:, :, None], 8, axis=2)
    # SKU 0 reports the following day on the histories that select SKU 1.
    y[:, :, 0] = (day + probe[:, None]) % 4
    raw = {
        "a": np.zeros((n, 4, 8), int),
        "h": h,
        "b": np.zeros(n, int),
        "d": np.zeros((n, 4), int),
        "retain": np.zeros_like(y),
        "y": y,
    }
    p = np.full((2, n, 2, 5, 6, 11, 4), 0.25, np.float32)
    p[..., 7, :] = np.eye(4)[h[:, 2:]][None, :, None, None]
    for bit in range(4):
        p[:, :, :, 1 + bit, :, 0, :] = np.eye(4)[bit]
    return raw, {
        "probe": probe,
        "p": p,
        "mass": np.full((n, 2, 4), 0.25),
        "ceiling": np.full((2, 2), 0.25),
    }


class MatrixScore(unittest.TestCase):
    def test_query_choice_and_four_futures(self):
        raw, policy = fixture()
        z = evaluate(raw, policy)
        self.assertEqual(z["decision"].shape, (2, 3, 12, 4, 6, 11))
        for j in range(2):
            np.testing.assert_array_equal(
                z["decision"][j, 0, ..., 0], raw["y"][..., 2:]
            )
            np.testing.assert_allclose(z["accuracy"][j, :, 0], [1, 0.5, 0.25])
            np.testing.assert_allclose(z["brier"][j, :, 0], [0, 1, 0.75])
        np.testing.assert_array_equal(z["exceptionCount"], [36, 36])
        np.testing.assert_array_equal(z["copy"][..., 7], 1)
        np.testing.assert_array_equal(z["byException"][:, 0, ..., 0], 1)
        np.testing.assert_array_equal(z["byForkBrier"][:, 0, :, 0], 0)
        np.testing.assert_array_equal(z["delta"], 0.75)
        np.testing.assert_array_equal(z["interval"], 0.75)
        self.assertTrue(z["internal"].all())
        self.assertTrue(z["improved"].all())

    def test_integrate_over_possible_receipts(self):
        raw, policy = fixture()
        policy["mass"][:, 0] = (0.1, 0.3, 0.3, 0.3)
        policy["mass"][:, 1] = (0.5, 1 / 6, 1 / 6, 1 / 6)
        policy["p"][:, :, :, 1, :, 10] = [1, 0, 0, 0]
        policy["ceiling"][:, 1] = [0.325, 0.475]
        z = evaluate(raw, policy)
        np.testing.assert_array_equal(z["ceiling"], [[0.475, 0.325, 0.25]] * 2)
        policy["ceiling"][0, 1] += 0.01
        with self.assertRaises(AssertionError):
            evaluate(raw, policy)

    def test_reselect_best_control_per_draw(self):
        n = 19
        g = np.random.default_rng(42).integers(7, size=(2, 3, n, 4, 11)) / 6
        z = _compare(g)
        draws = np.random.default_rng(837704).integers(n, size=(4096, n))
        w = (draws[:, :, None] == np.arange(n)).sum(axis=1)
        for j in range(2):
            r = w @ g[j, 0].mean(axis=1) / n
            controls = np.column_stack(
                (
                    r[:, 3:7],
                    w @ g[j, 2, :, :, 0].mean(axis=-1) / n,
                    r[:, [1, 2, 7, 8, 9]].max(axis=1),
                )
            )
            differences = r[:, :1] - controls
            ci = np.quantile(differences, [0.025, 0.975], axis=0).T
            np.testing.assert_allclose(z["interval"][j], ci, atol=1e-12, rtol=0)

    def test_reject_invalid_forecast(self):
        raw, policy = fixture()
        policy["p"][0, 1, 1, 4, 0, 0] = 0
        with self.assertRaises(ValueError):
            evaluate(raw, policy)
