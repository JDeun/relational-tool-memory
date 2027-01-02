import json
import unittest
from copy import deepcopy

import numpy as np
from field_memory import external, fit, predict

SEED = 486801101


def _sample(width, batch=11):
    rng = np.random.default_rng(SEED)
    old = rng.integers(2, size=(batch, 8, width)).astype(bool)
    recent = rng.integers(2, size=(batch, 2, width)).astype(bool)
    keep = rng.integers(2, size=(batch, width)).astype(bool)
    truth = rng.integers(width, size=batch)
    keep[np.arange(batch), truth] = True
    keep[0] = np.arange(width) == truth[0]
    return old, recent, keep, truth


class FieldMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = _sample(6, 256)
        cls.states = {
            mode: json.loads(json.dumps(fit(*cls.train, SEED, mode), allow_nan=False))
            for mode in ("inside", "late", "refit")
        }

    def test_serialization_and_ordered_batches(self):
        state = self.states["inside"]
        self.assertEqual(state, fit(*self.train, SEED, "inside"))
        self.assertEqual(len(state["loss"]), 2)
        first = fit(*(x[:128] for x in self.train), SEED, "inside")
        self.assertEqual(state["loss"][:1], first["loss"])
        self.assertEqual(self.states["refit"]["weights"]["sharp"], 0.0)

    def test_native_matches_external_at_variable_widths(self):
        for width in (2, 6, 10, 18):
            old, recent, keep, truth = _sample(width)
            for mode in ("inside", "off", "reverse", "late", "refit"):
                with self.subTest(width=width, mode=mode):
                    state = self.states.get(mode, self.states["inside"])
                    args = old, recent, keep, state, mode
                    p = predict(*args)
                    self.assertEqual(p.dtype, np.float64)
                    self.assertEqual(p.shape, keep.shape)
                    np.testing.assert_allclose(
                        p, external(*args), atol=1e-14, rtol=1e-13
                    )
                    np.testing.assert_allclose(p.sum(axis=1), 1)
                    self.assertTrue((p[~keep] == 0).all())
                    self.assertEqual(p[0, truth[0]], 1.0)

    def test_source_permutation(self):
        old, recent, keep, _ = _sample(6)
        order = [5, 2, 4, 1, 0, 3]
        for mode, state in self.states.items():
            p = predict(old, recent, keep, state, mode)
            permuted = predict(
                old[:, :, order], recent[:, :, order], keep[:, order], state, mode
            )
            np.testing.assert_allclose(permuted, p[:, order], atol=1e-14)

    def test_interventions(self):
        # Choose a read of just m and a constant local activation. With two
        # candidates the three placements have closed-form log odds.
        old = np.ones((1, 8, 2), bool)
        old[0, 0, 1] = False
        recent = np.ones((1, 2, 2), bool)
        keep = np.ones((1, 2), bool)
        state = deepcopy(self.states["inside"])
        w = state["weights"]
        for key, value in w.items():
            w[key] = np.zeros_like(value).tolist()
        w["bias"][0] = w["read"][0][0] = w["out"][0][0] = 1.0
        m0 = 1 / (1 + np.exp(-1.0))
        delta = np.tanh(1 + m0) - np.tanh(2 - m0)
        for mode, shift in (
            ("inside", delta),
            ("reverse", -delta),
            ("off", 0),
            ("refit", 0),
            ("late", 2 * m0 - 1),
        ):
            state["mode"] = mode if mode in ("late", "refit") else "inside"
            for method in (predict, external):
                p = method(old, recent, keep, state, mode)
                self.assertAlmostEqual(np.log(p[0, 0] / p[0, 1]), 1 + shift)

    def test_invalid_checkpoint_and_labels(self):
        old, recent, keep, truth = _sample(6)
        with self.assertRaises(ValueError):
            predict(old, recent, keep, self.states["refit"], "off")
        with self.assertRaises(ValueError):
            fit(old, recent, keep, truth, SEED, "reverse")
        truth[0] = (truth[0] + 1) % 6
        with self.assertRaises(ValueError):
            fit(old, recent, keep, truth, SEED, "inside")
        keep[0] = False
        with self.assertRaises(ValueError):
            external(old, recent, keep, self.states["inside"], "inside")
