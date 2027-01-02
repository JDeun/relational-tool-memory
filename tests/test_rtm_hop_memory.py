"""Synthetic checks for the per-candidate scoring and path interventions."""

import json
import unittest

import numpy as np
from rtm_hop_memory import fit, parameters, predict, reference


def examples():
    x = np.sin(np.arange(4 * 6 * 24).reshape(4, 6, 24) / 37.0)
    z = np.cos(np.arange(4 * 6 * 8).reshape(4, 6, 8) / 13.0)
    valid = np.arange(6)[None, :] < np.array([6, 3, 1, 5])[:, None]
    targets = np.array([4, 2, 0, 1])
    return x, z, valid, targets


class HopMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fits = {
            mode: fit(*examples(), 508109901, mode)
            for mode in ("inside", "removed", "late")
        }

    def test_terminal_weights_and_reproducibility(self):
        for mode, (model, losses) in self.fits.items():
            self.assertFalse(model.training)
            self.assertEqual(len(losses), 120)
            self.assertTrue(np.isfinite(losses).all())
            info = parameters(model)
            self.assertEqual(info["mode"], mode)
            self.assertEqual(info, json.loads(json.dumps(info, allow_nan=False)))
        a, b = self.fits["inside"]
        again, history = fit(*examples(), 508109901, "inside")
        self.assertEqual(parameters(a), parameters(again))
        self.assertEqual(b, history)

    def test_independent_equations_and_padding(self):
        x, z, mask, _ = examples()
        for model, _ in self.fits.values():
            actual = predict(model, x, z, mask)
            self.assertEqual(actual.dtype, np.float64)
            self.assertEqual(actual.shape, mask.shape)
            np.testing.assert_allclose(
                actual, reference(model, x, z, mask), atol=1e-12, rtol=1e-12
            )
            self.assertTrue((actual[~mask] == -1e6).all())
            padded = [np.where(mask[..., None], m, np.nan) for m in (x, z)]
            np.testing.assert_array_equal(predict(model, *padded, mask), actual)
            p = [4, 2, 0, 5, 1, 3]
            np.testing.assert_allclose(
                predict(model, x[:, p], z[:, p], mask[:, p]), actual[:, p], atol=1e-12
            )

    def test_signed_relation_contribution_and_erasure(self):
        x, z, mask, _ = examples()
        for mode, (model, _) in self.fits.items():
            saved = parameters(model)
            w = {k: np.array(v) for k, v in saved["state_dict"].items()}
            hidden = x @ w["own.weight"].T + w["own.bias"]
            for ablation, alpha in (("erase", 0), ("reverse", -1), ("normal", 1)):
                u = hidden.copy()
                if mode == "inside":
                    u += alpha * np.tanh(
                        z @ w["relation.weight"].T + w["relation.bias"]
                    )
                expected = np.tanh(u) @ w["read.weight"][0] + w["read.bias"][0]
                if mode == "late":
                    expected += alpha * (z @ w["late.weight"][0])
                out = predict(model, x, z, mask, ablation)
                np.testing.assert_allclose(out[mask], expected[mask], atol=1e-12)
                if mode == "removed" or not alpha:
                    other = predict(model, x, -z + 7, mask, ablation)
                    np.testing.assert_array_equal(out, other)
            self.assertEqual(saved, parameters(model))

    def test_reject_bad_targets_and_masks(self):
        x, z, mask, y = examples()
        for labels in ([4, 3, 0, 1], [-1, 2, 0, 1], y.astype(float), y[:, None]):
            with self.assertRaises(ValueError):
                fit(x, z, mask, labels, 508109901, "inside")
        m, _ = self.fits["inside"]
        with self.assertRaises(ValueError):
            predict(m, x, z, mask, "unknown")
        with self.assertRaises(ValueError):
            predict(m, x[..., :22], z, mask)
        with self.assertRaises(ValueError):
            predict(m, x, z, mask.astype(int))
        mask[0] = False
        with self.assertRaises(ValueError):
            predict(m, x, z, mask)
