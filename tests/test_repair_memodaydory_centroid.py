"""Synthetic tests of training-only means and fixed held-row writer inputs."""

import unittest

import numpy as np
from rtm_repair_memodaydory_centroid import predict
from rtm_repair_memodaydory_centroidcheck import verify


def fixture():
    layout = ((np.arange(32) * 13 + 7) % 32).reshape(8, 4)
    pair = np.repeat(layout.ravel(), 2)
    d = 11
    rows = np.arange(64)
    eye = np.eye(d)
    language = eye[pair % 2]
    context = eye[2 + pair // 4]
    side = (-1.0) ** rows[:, None]
    relation = side * eye[(pair + 5) % d]

    def features(u):
        return np.column_stack((u, relation, np.ones(64))).astype(np.float32)

    raw = {
        "x": features(0.8 * language + 0.6 * context),
        "z": features(0.6 * language + 0.8 * context * side),
        "base": np.linspace(-2, 3, 64, dtype=np.float32),
        "norm": np.tile(np.array([0.1, 100], np.float32), 32),
        "pre": np.cos((rows[:, None] + 1) * (np.arange(d) + 1) / 8).astype(np.float32),
    }
    coef = np.zeros((8, 3, 2, 56, 4))
    basis = np.empty((8, 4, d))
    for k in range(8):
        # Pick orthonormal rows separately in each fold.
        jac = raw["pre"][pair // 4 != k].astype(float)
        basis[k] = np.linalg.svd(jac, full_matrices=False)[2][:4]
        for p in range(3):
            rank = 4 if p == 2 else 1
            v = (np.arange(56)[:, None] + 3 * k + 1) * (np.arange(rank) + 1)
            coef[k, p, 1, :, :rank] = 0.03 * np.sin(v / (p + 2)) + 0.005
    prior = {"basis": basis, "coef": coef, "scores": np.zeros((3, 2, 3, 64))}
    expected = reference(raw, layout, prior)
    prior["scores"][:, 1, 2] = expected["scores"][:, 0]
    return raw, layout, prior, expected


def reference(raw, layout, prior):
    """Average the unrestricted row movements before applying the held limit."""
    pair = np.repeat(layout.ravel(), 2)
    jac = raw["pre"].astype(float)
    moves = np.zeros((3, 3, 64, 4))
    scores = np.empty((3, 3, 64))
    for fold in range(8):
        keep = pair // 4 != fold
        frame = prior["basis"][fold]
        sigma = np.linalg.norm(jac[keep] @ frame.T) / np.sqrt(56)
        for p, name in enumerate(("x", "z", "x")):
            features = raw[name][:, [*range(jac.shape[1]), -1]].astype(float)
            weights = features[keep].T @ prior["coef"][fold, p, 1]
            all_moves = features @ weights
            for i in np.flatnonzero(~keep):
                same = keep & (pair % 2 == pair[i] % 2)
                choices = (
                    all_moves[i],
                    all_moves[keep].mean(0),
                    all_moves[same].mean(0),
                )
                for j, v in enumerate(choices):
                    bound = 0.05 * sigma * float(raw["norm"][i])
                    length = np.linalg.norm(v)
                    used = v if length <= bound else v * bound / length
                    moves[p, j, i] = used
                    delta = jac[i] @ (used @ frame / sigma) if p == 2 else used[0]
                    scores[p, j, i] = raw["base"][i] + delta
    return {"moves": moves, "scores": scores}


class CentroidTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.layout, self.prior, self.expected = fixture()

    def test_means_of_unrestricted_moves_and_held_scores(self):
        result = predict(self.raw, self.layout, self.prior)
        for key, expected in self.expected.items():
            self.assertEqual(result[key].dtype, np.float64)
            np.testing.assert_allclose(result[key], expected, atol=1e-11, rtol=0)
        moves = result["moves"]
        np.testing.assert_array_equal(moves[:2, :, :, 1:], 0)
        for p in range(3):
            self.assertFalse(np.allclose(moves[p, 0], moves[p, 1]))
            self.assertFalse(np.allclose(moves[p, 1], moves[p, 2]))
        self.assertTrue(verify(self.raw, self.layout, self.prior, result)["reproduced"])

    def test_held_features_do_not_enter_means(self):
        held = np.repeat(self.layout.ravel() // 4 == 3, 2)
        raw = {key: a.copy() for key, a in self.raw.items()}
        for name in ("x", "z"):
            raw[name][held, :11] *= -1
        altered = reference(raw, self.layout, self.prior)
        self.prior["scores"][:, 1, 2] = altered["scores"][:, 0]
        result = predict(raw, self.layout, self.prior)
        for key, old in self.expected.items():
            np.testing.assert_allclose(
                result[key][:, 1:, held], old[:, 1:, held], rtol=0, atol=1e-11
            )
            self.assertFalse(np.allclose(result[key][:, 0, held], old[:, 0, held]))

    def test_ignores_relation_and_unused_fit(self):
        for name in ("x", "z"):
            self.raw[name][:, 11:-1] *= -1
        self.prior["coef"][:, :, 0] += 10
        actual = predict(self.raw, self.layout, self.prior)
        for key, expected in self.expected.items():
            np.testing.assert_allclose(actual[key], expected, atol=1e-11, rtol=0)

    def test_held_gradient_changes_scores_but_not_movements(self):
        held = np.repeat(self.layout.ravel() // 4 == 4, 2)
        self.raw["pre"][held] *= -1
        result = predict(self.raw, self.layout, self.prior)
        np.testing.assert_allclose(
            result["moves"][:, :, held],
            self.expected["moves"][:, :, held],
            rtol=0,
            atol=1e-11,
        )
        old = self.expected["scores"][:, :, held]
        new = result["scores"][:, :, held]
        np.testing.assert_allclose(new[:2], old[:2], rtol=0, atol=1e-11)
        base = self.raw["base"][held].astype(float)
        np.testing.assert_allclose(new[2] - base, base - old[2], rtol=0, atol=1e-11)

    def test_layout_and_tamper_detection(self):
        raw, layout, prior = self.raw, self.layout, self.prior
        duplicate = layout.copy()
        duplicate[0, 0] = duplicate[1, 0]
        for bad in (duplicate, layout.ravel(), layout + 1):
            with self.assertRaises((ValueError, AssertionError)):
                predict(raw, bad, prior)
        result = predict(raw, layout, prior)
        for key, where in (("moves", (2, 2, 5, 1)), ("scores", (1, 1, 20))):
            corrupted = result[key].copy()
            corrupted[where] += 0.1
            with self.assertRaises((ValueError, AssertionError, ArithmeticError)):
                verify(raw, layout, prior, {**result, key: corrupted})
        prior["scores"][2, 1, 2, 5] += 0.1
        with self.assertRaises((ValueError, AssertionError, ArithmeticError)):
            verify(raw, layout, prior, result)
