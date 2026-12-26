import unittest

import numpy as np
from rtm_repair_poolrisk_policy import posterior
from rtm_repair_riskwrite_decision import evaluate
from rtm_repair_riskwrite_inputs import channels, states
from rtm_repair_riskwrite_policy import analytical
from rtm_repair_riskwrite_score import integrate


class TestNewRisk(unittest.TestCase):
    def test_matched_grid(self):
        rng = np.random.default_rng(883)
        p = rng.dirichlet(np.ones(4), size=(2, 9, 16))
        q = 0.5 * (p[..., [1, 0, 3, 2]] + p[..., [2, 3, 0, 1]])
        r = rng.integers(2, size=(2, 9, 3, 16, 2))
        r[:, :, :, 8:] = -1
        rho, _ = posterior(p, q, r)
        a = states(p, q, r)
        np.testing.assert_allclose(a[..., 0], rho, rtol=0, atol=1e-12)
        self.assertTrue((a[..., 1] > 0).all())
        r[0, 0, 0, 1, 0] = -1
        with self.assertRaises(ValueError):
            states(p, q, r)

    def test_query_axis(self):
        p = np.array([0.13, 0.64, 0.15, 0.08])
        probs = np.broadcast_to(p, (2, 7, 8, 4))
        probe = np.zeros((2, 2, 7, 8), int)
        probe[1] = 1
        moments = np.zeros((2, 7, 3, 2))
        moments[..., 0] = [0, 0.5, 1]
        z = channels(probs, probe, moments)
        self.assertEqual(z.shape, (2, 2, 7, 3, 8, 2, 4))
        np.testing.assert_allclose(z[0, ..., 0], -0.44)
        np.testing.assert_allclose(z[1, ..., 0], 0.54)
        for i in range(2):
            for c, r in enumerate([0, 0.5, 1]):
                law = (1 - r) * p + r * (p[[1, 0, 3, 2]] + p[[2, 3, 0, 1]]) / 2
                tbl = law.reshape(2, 2)
                if i:
                    tbl = tbl.T
                np.testing.assert_allclose(
                    analytical(z[i, 0, 0, c, 0]), 2 * (tbl[:, 0] - tbl[:, 1])
                )

    def test_panel_integrity(self):
        data = {
            "family": np.zeros((2, 128, 24), int),
            "start": np.zeros((2, 128, 24), np.uint8),
        }
        features = {"probe": np.zeros((2, 2, 128, 8), np.uint8)}
        selection = {"answers": np.zeros((2, 128, 3, 2, 12, 8, 2), np.uint8)}
        answers = selection["answers"]
        answers[:, :, :, :, 0, ..., 1] = 1
        answers[:, :, :, :, 11, ..., 1] = 1
        table = np.arange(96).reshape(6, 2, 4, 2).astype(str)
        priv = {
            "truth": np.broadcast_to([0.5, 0.0, 0.0, 0.5], (2, 128, 8, 4)),
            "rho": np.broadcast_to([0.1, 0.5, 0.9], (2, 128, 3)),
        }
        score = integrate(data, features, selection, priv, table)
        for k in range(3):
            np.testing.assert_allclose(
                score["rate"][:, :, k, :, 0], 1 - priv["rho"][0, 0, k]
            )
        audit = {
            "max" + k + "Error": 0
            for k in ("Base", "Gradient", "Live", "Ordinary", "Score")
        }
        audit["passed"] = True
        verdict = evaluate(score, selection, audit)
        self.assertFalse(verdict["screen"])
        self.assertFalse(verdict["localScreen"])
        audit["maxLiveError"] = np.nan
        with self.assertRaises(ValueError):
            evaluate(score, selection, audit)
