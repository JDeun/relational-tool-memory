"""Replay and exchange checks for the synthetic layer-42 training protocol."""

import unittest

import numpy as np
from rtm_repair_memodaydory_recall import replay, score
from rtm_repair_memodaydory_recall_fit import features, fit


class MemoryAudit(unittest.TestCase):
    def test_replay_and_reconstruction(self):
        rng = np.random.default_rng(111226)
        x = rng.normal(size=(16, 2, 17)).astype(np.float32)
        y = rng.choice([-1, 1], size=16).astype(np.int8)
        groups = np.repeat(np.arange(4), 4)
        result = replay(x, y, groups)
        self.assertEqual(result["weight"].tobytes(), fit(x[:, ::-1], y).tobytes())
        for g in range(4):
            pick = groups == g
            alt = y.copy()
            alt[pick] *= -1
            np.testing.assert_allclose(
                result["changed"][g], features(x) @ fit(x, alt).astype(float)
            )
            np.testing.assert_allclose(result["held"][pick], result["removed"][g, pick])
            np.testing.assert_array_equal(
                result["held"][pick], replay(x, alt, groups)["held"][pick]
            )

    def test_threshold(self):
        got = score(
            np.array([0, 0.25, -0.25, -0.01, 0.33]), np.array([-1, 1, -1, 1, -1])
        )
        self.assertEqual(
            got, {"n": 5, "right": 2, "wrong": 1, "abstain": 2, "forced": 3}
        )

    def test_tensor_features(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("requires torch")
        from rtm_repair_memodaydory_recall_model import features as model_features

        x = np.random.default_rng(11).normal(size=(8, 2, 15)).astype(np.float32)
        x[2, 0] = x[2, 1]
        x[4] = 0
        np.testing.assert_allclose(
            model_features(
                torch.tensor(x.reshape(16, 15), dtype=torch.float64)
            ).numpy(),
            features(x),
            atol=1e-12,
        )
