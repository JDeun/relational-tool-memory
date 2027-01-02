"""Predicted choices must precede native evidence, and corrections must be local."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as task
import rtm_regex_alert_backbone as run


class AlertBackbone(unittest.TestCase):
    def test_pairwise_odds(self):
        values = np.array(
            [[0.2, 0.7, 0.1], [0.01, 0.34, 0.65], [0.999, 0.0005, 0.0005]]
        )
        x = values[:, [0, 2]]
        np.testing.assert_allclose(
            run.combine(x / (x + values[:, 1:2])), values, rtol=0, atol=1e-13
        )

    def test_conditional_fit_uses_compatible_training_rows_only(self):
        rng = np.random.default_rng(712)
        f = rng.standard_normal((320, 5, 16))
        p = rng.dirichlet(np.ones(3), 320)
        y = np.tile([0, 1, 2], 100)
        res = run.fit(f, p, y, 0)
        f[2:300:3] += 10
        f[310:] -= 1
        other = run.fit(f, p, y, 0)
        for k in run.FIELDS:
            np.testing.assert_array_equal(res[k], other[k])
        np.testing.assert_array_equal(
            res["conditional"][:, :10], other["conditional"][:, :10]
        )
        np.testing.assert_allclose(
            res["conditional"][-1], p[300:, 0] / p[300:, :2].sum(-1), rtol=0, atol=1e-12
        )

    def test_invalid_checks_rejected_before_model(self):
        with self.assertRaises(ValueError):
            run.answered(None, None, np.ones((task.N, 3, 2)))

    def test_synthetic_replay(self):
        rng = np.random.default_rng(734)
        proj = rng.normal(size=(16, 80))

        def simulated(reader, z):
            return (z.reshape(-1, 16) @ proj).reshape(-1, 5, 16)

        v = {
            "history": rng.integers(3, size=(3, 180, 12)),
            "labels": rng.integers(3, size=(3, 180)),
            "test": rng.integers(3, size=(200, 12)),
        }
        with (
            patch.object(task, "N", 200),
            patch.object(task, "D", 180),
            patch.object(run.net, "extract", simulated),
        ):
            prior, _ = run.first(None, v)
            after, _ = run.answered(None, v, np.tile(task.PAIRS, (200, 1, 1)))
        self.assertEqual(prior["actions"].shape, (3, 8, 200))
        self.assertEqual(after["conditional"].shape, (3, 2, 8, 200))
        np.testing.assert_array_equal(after["changed"], [200, 200])
        np.testing.assert_array_equal(after["restored"], [0, 0])
        for i, k in enumerate(run.HEADS):
            p = task.prior(v["test"])
            np.testing.assert_allclose(
                after["conditional"][0, i, -1],
                p[:, k] / (p[:, k] + p[:, 1]),
                atol=1e-12,
                rtol=0,
            )
