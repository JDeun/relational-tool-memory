"""Synthetic primal regressions to check the reduced spectral replay."""

import unittest

import numpy as np
from rtm_repair_memodayboth_math import audit


def _toy(zero=False):
    rng = np.random.default_rng(400)
    width = 5
    train = rng.normal(size=(2, 256, width))
    a, b = rng.normal(size=(2, 2, 512, width))
    if zero:
        train.fill(0)
        a.fill(0)
        b.fill(0)
    idx = np.arange(256)
    labels = np.where((idx >> (2 - idx % 2)) & 1, -1, 1)
    signs = np.array([-1, 1, -1])
    rank = rng.normal(size=(3, 2, 2, width))
    ep = {"label": labels, "toy_orientation": signs, "toy_learned": rank}
    raw = {"train": train, "left": a, "right": b}
    swapped = train[:, idx ^ 1]
    other = labels[idx ^ 1]
    centers, weights, offsets = [], [], []

    def design(states, center):
        x = states - center[:, None]
        return np.concatenate(
            [
                row / np.maximum(np.linalg.norm(row, axis=1, keepdims=True), 1e-30)
                for row in x
            ],
            axis=1,
        ) / np.sqrt(2)

    for key, inputs, targets, query in (
        ("u", (train + swapped) / 2, (labels + other) / 2, (a + b) / 2),
        ("v", train - swapped, (labels - other) / 2, a - b),
        ("single", train, labels, a),
    ):
        center = np.zeros_like(a[:, 0]) if key == "v" else inputs.mean(axis=1)
        x = design(inputs, center)
        # Use all 256 examples, solving in feature space with a free intercept.
        feats = np.column_stack((x, np.ones(len(x))))
        penalty = np.eye(feats.shape[1])
        penalty[-1, -1] = 0.0
        coef = np.column_stack(
            [
                np.linalg.solve(feats.T @ feats + p * penalty, feats.T @ targets)
                for p in (1, 0.01)
            ]
        )
        raw[key] = design(query, center) @ coef[:-1] + coef[-1]
        centers.append(center)
        weights.append(coef[:-1])
        offsets.append(coef[-1])
    raw["centers"] = np.stack(centers)
    raw["weights"] = np.stack(weights)
    raw["offsets"] = np.stack(offsets)
    h = np.stack([a[0], b[0]])
    rms = np.sqrt(np.maximum(1e-12, np.mean(h * h, axis=-1)))
    gate = np.tanh(3 * (raw["u"] + raw["v"])[:, 0])
    raw["delta"] = np.einsum(
        "sh,s,an,a,n->sanh", rank[:, 0, 1], signs, rms, [1, -1], gate
    ).astype(np.float32)
    return raw, ep


class TestSpectralReplay(unittest.TestCase):
    def test_primal_fit_and_edit(self):
        raw, ep = _toy()
        result = audit(raw, ep, "toy")
        self.assertTrue(result["mathValid"])
        self.assertLess(result["weightError"], 1e-8)
        self.assertLess(result["scoreError"], 1e-8)
        self.assertLess(result["editError"], 1e-5)
        self.assertEqual(result["directFlip"], 0)

    def test_zero_states_and_primary_tie(self):
        raw, ep = _toy(zero=True)
        self.assertTrue(audit(raw, ep, "toy")["mathValid"])
        raw["v"][4, 0] = -1e-10
        result = audit(raw, ep, "toy")
        self.assertFalse(result["mathValid"])
        self.assertEqual(result["directFlip"], 1)

    def test_training_label_and_coefficient_changes(self):
        raw, ep = _toy()
        ep["label"][0] *= -1
        self.assertFalse(audit(raw, ep, "toy")["mathValid"])
        ep["label"][0] *= -1
        raw["weights"][2, 1, 1] += 0.001
        self.assertFalse(audit(raw, ep, "toy")["mathValid"])

    def test_score_and_opposite_edit_drift(self):
        raw, ep = _toy()
        raw["single"][10, 1] += 0.02
        self.assertFalse(audit(raw, ep, "toy")["mathValid"])
        raw["single"][10, 1] -= 0.02
        raw["delta"][1, 1, 7, 2] += 0.01
        self.assertFalse(audit(raw, ep, "toy")["mathValid"])

    def test_malformed_input(self):
        raw, ep = _toy()
        with self.assertRaises(ValueError):
            audit({**raw, "u": raw["u"][:, 0]}, ep, "toy")
        raw["delta"][0, 0, 1, 1] = np.inf
        with self.assertRaises(ValueError):
            audit(raw, ep, "toy")
