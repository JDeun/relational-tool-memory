"""Check the data firewall, prefix-only fitting and the calibrated null path."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rtm_rounding_backbone as b


class TestBackbone(unittest.TestCase):
    def test_train_prefix_and_newton(self):
        rng = np.random.default_rng(19)
        z = rng.normal(size=(240, 5, 16))
        x = rng.normal(size=240)
        y = (z[:180, 0, 0] + rng.normal(size=180) > 0).astype(float)
        costs = np.array([[0.04, 0.02, 0.001], [0.05, 0.08, 0.4]])
        first = b.correct(z, x, y, costs)
        z[180:] = rng.normal(size=z[180:].shape) * 11
        x[180:] += 2
        second = b.correct(z, x, y, costs)
        for key in ("coef", "trainCenter", "trainScale", "lossTrace"):
            np.testing.assert_array_equal(first[key], second[key])
        self.assertTrue((np.diff(first["lossTrace"], axis=1) <= 0).all())
        self.assertGreater(first["coef"][0, 1], 0)
        self.assertTrue((first["coef"][-1, 2:] == 0).all())
        # Confirm all fit gradients vanish including the unpenalized intercept.
        for i in range(5):
            design = (z[:180, i] - first["trainCenter"][i]) / first["trainScale"][i]
            r = first["probabilities"][:180, i] - y
            self.assertLess(abs(r.mean()), 1e-7)
            np.testing.assert_allclose(
                design.T @ r / 180, -0.001 * first["coef"][i, 1:], atol=1e-7, rtol=0
            )
        z[180:, 0] = 0
        silenced = b.correct(z, x, y, costs)
        np.testing.assert_allclose(
            silenced["silent"][180:],
            silenced["probabilities"][180:, 0],
            atol=1e-13,
            rtol=0,
        )

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "unexpected.npz"
            np.savez(file, answer=np.arange(12))
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                b.read(file)

    def test_locked_inputs(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "research/results/rtm-autoresearch-5774-rounding-inputs.npz"
        )
        data = b.read(path)
        self.assertEqual(set(data), {"states", "logits", "y", "costs"})
        self.assertEqual(len(data["y"]), 8192)
        z = b.writes(data["states"][0])
        self.assertEqual(z.shape, (14336, 8, 2))
        self.assertLess(np.abs(z).max(), 0.15)
        np.testing.assert_array_equal(z[8192:10240], z[-2048:])
