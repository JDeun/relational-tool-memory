"""Synthetic two-source checks of pre-call acceptance benefit fits."""

import unittest

import numpy as np
import rtm_repair_memotransferaccept_fit as fit
from rtm_repair_memotransfercheck_data import TRUST, fit_allocators


def fixture():
    dev = {"profiles": TRUST, "testKey": np.zeros((64, 2, 2, 2, 2, 3, 19))}
    m = np.zeros((2, 3, 64, 2, 2, 2, 17))
    return dev, {"margins": m, "coef": np.zeros(171)}


class Acceptance(unittest.TestCase):
    def test_reader_following_one_slot(self):
        d, z = fixture()
        m = z["margins"]
        m[0, ..., 0] = 1 - 2 * np.arange(2)[:, None]
        m[1, ..., 0] = 1 - 2 * np.arange(2)
        m[..., 14:16] = m[..., :1]
        z["vote"] = np.sign(m)
        w = fit.fit(d, z)
        self.assertEqual(w.shape, (3, 2, 2, 14))
        np.testing.assert_array_equal(w[2], 0)
        np.testing.assert_array_equal(w[:, :, :, 3:], 0)
        for slot in (0, 1):
            np.testing.assert_array_equal(w[slot, 1 - slot], 0)
            error = fit.RATES[:, slot].mean()
            # Scoring the correct replacement always succeeds, the wrong one always fails.
            avg = (1 + 12 * fit.RATES.mean(0)) / 14
            estimate = w[slot, slot, :, 0] + w[slot, slot, :, 1:3] @ avg
            np.testing.assert_allclose(estimate, [error, error - 1], atol=1e-12, rtol=0)

    def test_half_credit(self):
        i, j = np.indices((13, 13)).reshape(2, -1)
        v = np.zeros((169, 1, 1, 2, 2))
        v[..., 0, :] = 1
        mass, delta = fit._targets(v, i, j)
        np.testing.assert_allclose(mass.sum(), 1, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(delta[1], 0)
        np.testing.assert_allclose(delta[0, 0] - delta[0, 1], 0.5, atol=1e-12, rtol=0)

    def test_directional_identity(self):
        d, z = fixture()
        rng = np.random.default_rng(7972)
        m = z["margins"]
        m[..., 0] = rng.normal(size=m[..., 0].shape)
        m[..., 14:16] = rng.normal(size=m[..., 14:16].shape)
        d["testKey"][..., 0, 0] = rng.normal(size=d["testKey"][..., 0, 0].shape)
        z["coef"][0] = 1
        m[..., 8] = d["testKey"][..., 0, 0, 0]
        z["vote"] = np.sign(m)
        w = fit.fit(d, z)
        np.testing.assert_allclose(
            w[:, 0, 0] - w[:, 1, 0], fit_allocators(d, z)[:, 0], atol=1e-12, rtol=0
        )
