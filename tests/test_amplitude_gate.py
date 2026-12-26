"""Synthetic checks of per-display trust and tool exclusion in R5915."""

import unittest

import numpy as np
from rtm_amplitude_gate import gate


class AmplitudeGate(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5915)
        order = rng.permutation(224)
        self.pairs = order[:128].reshape(64, 2)
        self.fold = np.full(224, 16)
        self.fold[order[:128]] = np.arange(128) // 8
        self.t = np.tanh(rng.normal(size=224))
        self.c = rng.uniform(-0.1, 0.1, 224)
        self.t[order[::13]] = 0

    def test_penalized_intercept_and_all_folds(self):
        v = gate(self.t, self.c, self.pairs, self.fold)
        self.assertEqual(v["take"].dtype, bool)
        labels = np.full(224, np.nan)
        for a, b in self.pairs:
            labels[a] = (self.t[a] > 0) * 1 - (self.t[a] < 0) * 1
            labels[b] = (self.t[b] < 0) * 1 - (self.t[b] > 0) * 1
        for i in range(17):
            train = (self.fold != i) & (self.fold != 16)
            scale = np.linalg.norm(self.c[train]) / np.sqrt(train.sum())
            self.assertAlmostEqual(v["rms"][i], scale)
            x = np.array(
                [
                    [1, abs(t), abs(c) / scale, t * c / scale, abs(t * c) / scale]
                    for t, c in zip(self.t, self.c, strict=True)
                ]
            )
            w = np.linalg.lstsq(
                np.vstack((x[train], np.eye(5))),
                np.concatenate((labels[train], np.zeros(5))),
                rcond=None,
            )[0]
            np.testing.assert_allclose(v["coef"][i], w, atol=1e-12, rtol=0)
            out = self.fold == i
            z = x[out] @ w
            np.testing.assert_allclose(v["score"][out], z, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(v["take"][out], (z > 0) & (self.t[out] != 0))

    def test_transfer_isolation(self):
        old = gate(self.t, self.c, self.pairs, self.fold)
        held = self.fold == 16
        self.c[held] = 1
        self.t[held] = 0.9
        new = gate(self.t, self.c, self.pairs, self.fold)
        for k in ("rms", "coef"):
            np.testing.assert_array_equal(new[k], old[k])
        for k in ("take", "score"):
            np.testing.assert_array_equal(new[k][~held], old[k][~held])
        self.assertFalse(np.array_equal(new["score"][held], old["score"][held]))

    def test_tool_labels_and_scale_excluded(self):
        old = gate(self.t, self.c, self.pairs, self.fold)
        held = self.fold == 7
        pairs = self.pairs.copy()
        idx = held[pairs[:, 0]]
        pairs[idx] = pairs[idx, ::-1]
        other = gate(self.t, self.c, pairs, self.fold)
        np.testing.assert_array_equal(old["score"][held], other["score"][held])
        self.assertFalse(np.array_equal(old["coef"][16], other["coef"][16]))
        self.c[held] = 1
        self.t[held] *= -1
        new = gate(self.t, self.c, pairs, self.fold)
        for k in ("rms", "coef"):
            np.testing.assert_array_equal(new[k][7], old[k][7])
        self.assertNotEqual(old["rms"][16], new["rms"][16])

    def test_both_kinds_of_tie_abstain(self):
        t, c = np.ones(224), np.zeros(224)
        v = gate(t, c, self.pairs, self.fold)
        np.testing.assert_array_equal(v["score"], 0)
        self.assertFalse(v["take"].any())
        t[self.pairs[:, 1]] = -1
        t[self.fold == 16] = 0
        v = gate(t, c, self.pairs, self.fold)
        self.assertTrue((v["score"] > 0).all())
        np.testing.assert_array_equal(v["take"], self.fold < 16)
        np.testing.assert_array_equal(v["rms"], 0)

    def test_invalid_inputs_and_label_leakage(self):
        for replacement in (
            self.pairs[1, 0],
            np.flatnonzero(self.fold == 16)[0],
            -1,
            224,
        ):
            bad = self.pairs.copy()
            bad[0, 0] = replacement
            with self.assertRaises(ValueError):
                gate(self.t, self.c, bad, self.fold)
        split = self.pairs.copy()
        split[[0, 4], 0] = split[[4, 0], 0]
        for args in (
            (self.t, self.c, split, self.fold),
            (self.t, self.c, self.pairs.astype(float), self.fold),
            (self.t, self.c, self.pairs, self.fold + 1),
            (self.t[:128], self.c, self.pairs, self.fold),
            (np.full(224, np.nan), self.c, self.pairs, self.fold),
            (self.t, np.full(224, np.inf), self.pairs, self.fold),
        ):
            with self.assertRaises(ValueError):
                gate(*args)
