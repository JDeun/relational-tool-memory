"""Differential checks against the learned model on tiny synthetic windows."""

import unittest

import numpy as np
import torch
from rtm_qos_memory import Memory, coefficients, features, tensor
from rtm_qos_reference import choose, predict


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(117)
        self.h = rng.normal(size=(5, 12, 12)) * np.geomspace(0.001, 6, 12)
        self.v = rng.normal(size=(5, 2))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(312)
            self.model = Memory("inside").eval().requires_grad_(False)
        self.par = coefficients(self.model)

    def compare(self, indices=None):
        h = self.h
        state = tensor(features(h))
        reference = choose(h, self.par)
        np.testing.assert_array_equal(reference, self.model.choose(state).numpy())
        if indices is None:
            indices = reference
        expected = self.model(
            state, torch.tensor(indices, dtype=torch.long), torch.from_numpy(self.v)
        )
        out = predict(h, indices, self.v, self.par)
        self.assertEqual(out.shape, (len(h), 4))
        np.testing.assert_allclose(out, expected.numpy(), rtol=2e-12, atol=2e-12)
        return out

    def test_general_and_nonpolicy_probes(self):
        self.compare()
        self.compare(np.array([[7, 0], [4, 2], [3, 1], [0, 6], [5, 6]]))

    def test_missing(self):
        self.h[0, -3:, 0] = np.nan
        self.h[1, 3:6, 3] = np.nan
        self.h[2, ::4, 5:] = np.nan
        self.h[3, 5:8, :] = np.nan
        self.v[1:, 0] = np.nan
        self.v[2:, 1] = np.nan
        self.compare()

    def test_constants_and_ties(self):
        self.h.fill(2.0)
        self.h[0, 0, :] = np.nan
        np.testing.assert_array_equal(choose(self.h, self.par), np.tile([0, 1], (5, 1)))
        self.compare()

    def test_no_revelations(self):
        self.v.fill(np.nan)
        left = self.compare()
        right = self.compare(np.tile([6, 7], (5, 1)))
        np.testing.assert_allclose(left, right, rtol=0.0, atol=0.0)

    def test_independent_coefficients(self):
        self.v[0, 0] = np.nan
        self.h[:, ::6, 4:] = np.nan
        p = {k: v.tolist() for k, v in self.par.items()}
        idx = choose(self.h, p)
        self.assertTrue(np.isfinite(predict(self.h, idx, self.v, p)).all())
        np.testing.assert_allclose(self.compare(), predict(self.h, idx, self.v, p))

    def test_input_bounds(self):
        with self.assertRaises(ValueError):
            predict(self.h, np.zeros((5, 2), dtype=int), self.v, self.par)
        with self.assertRaises(ValueError):
            predict(self.h, choose(self.h, self.par), np.zeros((5, 8)), self.par)
        bad = self.h.copy()
        bad[:, 0:4, 0] = np.nan
        with self.assertRaises(ValueError):
            choose(bad, self.par)
