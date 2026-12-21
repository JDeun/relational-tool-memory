"""Tests for the mirrored write study without revealing held outputs."""

import unittest

import numpy as np
import rtm_repair_focus_reverse as reverse
import rtm_repair_focus_train as train
import torch
from test_repair_focus_reference import verify

score = reverse.score
run = score.policy.run


class TestFocus(unittest.TestCase):
    def test_mirrors(self):
        # All contexts agree on the response here. Only the public posterior enters.
        a = {"train": np.arange(96) % 2}
        c = {"answers": np.ones((8, 2), int)}
        z = {"weight": np.ones((2, 2), int)}
        b = {"policy": np.ones((5, 2, 8)) / 8}
        idx = np.zeros((4, 17, 2), int)
        idx[:, 2::2] = 1
        v = {"index": idx, "part": np.array([[-0.2, -0.5], [0.2, 0.5]])}
        x = train.sample(1, a, c, z, b, v)
        self.assertEqual(len(x["target"]), 4096)
        self.assertTrue(x["receipt"][:, 2].all())
        np.testing.assert_array_equal(x["row"][::2], x["row"][1::2])
        expected = np.where(x["row"][::2] % 2, 0.15, 0.85)
        np.testing.assert_allclose(x["target"][::2], expected)
        np.testing.assert_allclose(x["target"][1::2], 1 - expected)
        np.testing.assert_equal(reverse.opposite(v), [1, 0])

    def test_base_feature_separate_from_reversal(self):
        x = torch.arange(12, dtype=torch.double).reshape(2, 6)
        part = torch.tensor([[0.1, 0.2], [-0.1, -0.2]])
        z = run.extended(x, part, torch.tensor(-0.37))
        self.assertEqual(z.shape, (2, 13))
        torch.testing.assert_close(z[0, :12], -z[1, :12])
        self.assertEqual(z[0, -1], z[1, -1])

    def test_policy_reader_mapping(self):
        n = len(score.policy.ARMS)
        self.assertEqual(len(score.policy.PART), n)
        self.assertEqual(len(score.policy.HEAD), n)
        self.assertEqual(
            score.policy.ARMS[score.policy.EXT],
            ("raw", "subtract", "contrast", "sum", "ridge", "linear", "tanh"),
        )
        self.assertEqual(
            score.policy.ARMS[score.policy.MATCH], ("pureEpisode", "pureRelation")
        )
        self.assertEqual(score.policy.ARMS[15:], ("episode", "relation", "trust80"))

    def test_both_averages_required_for_every_seed(self):
        x = np.full((2, 2, 18, 5, 6, 4), 0.61)
        x[:, :, 0, :, -1] = 0.65
        self.assertTrue(score.gates(x).all())
        x[1, 0, 1, 1:, -1] = 0.653
        x[0, 1, 6, 0, -1, 1] = 0.671
        passed = score.gates(x)
        self.assertFalse(passed[1, 0, 1])
        self.assertFalse(passed[0, 1, -1])
        self.assertTrue(passed[0, 0].all())

    def test_aggregation_agrees_with_rule_loop(self):
        rng = np.random.default_rng(822)
        kinds = np.repeat(np.arange(3), 2)
        c = {"kind": kinds, "answers": rng.integers(2, size=(8, 6))}
        z = {"target": rng.integers(2, size=(8, 6))}
        b = {"policy": rng.dirichlet(np.ones(8), size=(5, 8))}
        v = {"index": rng.integers(5, size=(4, 17, 8))}
        w = np.tile(rng.integers(1, 20, size=(8, 2)), (1, 3))
        heads, parts = score.policy.HEAD, score.policy.PART
        choice = rng.integers(-1, 2, size=(2, 2, 15, 7, 5))
        topic = rng.integers(2, size=7)
        family = rng.integers(6, size=7)
        point = np.broadcast_to(np.array([[0.8275, 0.4], [0.4, 0.8275]]), (6, 2, 2))
        pay = score.choices_costs(family, choice[:, :, heads], topic, point)
        rx = score.aggregate(c, z, b, v, w, pay, parts)
        ref = verify(c, z, b, v, w, choice, topic, heads, parts)
        np.testing.assert_allclose(rx, ref, atol=1e-12, rtol=0)
