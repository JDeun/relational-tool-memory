"""Paired-source sampling, information controls and replay checks."""

import unittest

import numpy as np
import rtm_repair_ordered_cluster as cluster
import rtm_repair_ordered_conflict as conflict
import rtm_repair_ordered_restore as restore
import rtm_repair_ordered_run as train
import torch
from test_repair_ordered_reference import reference

score = cluster.score
policy = score.policy


class TestOrdered(unittest.TestCase):
    def test_antisymmetric_sample(self):
        mass = np.array([0.1, 0.1, 0.4, 0.4])
        reverse = np.array([1, 0, 3, 2])
        ix = score.sample.draw(np.random.default_rng(8), mass, reverse, 13)
        self.assertEqual(ix.shape, (13, 4, 2))
        np.testing.assert_array_equal(reverse[ix[:, 0]], ix[:, 3])
        np.testing.assert_array_equal(ix[:, 0, 0], ix[:, 1, 0])
        np.testing.assert_array_equal(ix[:, 0, 1], ix[:, 2, 1])
        with self.assertRaises(ValueError):
            score.sample.draw(
                np.random.default_rng(9), np.array([0.1, 0.3, 0.4, 0.2]), reverse, 13
            )

    def test_source_exchange_keeps_mean_and_reverses_contrast(self):
        features = torch.arange(12).reshape(2, 6).double()
        inputs = torch.tensor([[[0.2, 0.4], [-0.6, 0.5]], [[0.3, 0.1], [-0.3, -0.1]]])
        a = train.extended(features, inputs, torch.tensor(0.7))
        b = train.extended(features, inputs.flip(1), torch.tensor(0.7))
        self.assertEqual(a.shape, (2, 15))
        torch.testing.assert_close(a[:, :12], b[:, :12])
        torch.testing.assert_close(a[:, 12:14], -b[:, 12:14])
        torch.testing.assert_close(a[:, 14], b[:, 14])
        self.assertFalse(a[1, :12].any())

    def test_strength_can_reverse_hard_decision(self):
        x = np.array([[0.01, 0.99], [-0.1, 0.5], [0.6, -0.2]])
        hard, soft = policy.read(np.array([[0.3]]), x)
        np.testing.assert_array_equal(np.sign(hard), [[[1, -1, 1]]])
        np.testing.assert_array_equal(np.sign(soft), [[[-1, -1, 1]]])

    def test_uniform_tie_keeps_relative_strength(self):
        x = np.array([[0.8, 0.8], [0.7, 0.8], [0.9, 0.8]])
        hard, soft = policy.read(np.array([[0.0]]), x)
        np.testing.assert_array_equal(hard, soft)
        np.testing.assert_array_equal(np.sign(hard), [[[0, -1, 1]]])

    def test_partition_is_balanced_and_matches_reference(self):
        rng = np.random.default_rng(7)
        xy = np.array([[0.8, 0.5], [0.8, -0.5], [-0.8, 0.5], [-0.8, -0.5]])
        c = np.tile(xy, (2, 4, 1, 1))
        y = np.array([0, 1, 0, 1])
        choices = rng.integers(-1, 2, (2, 2, 30, 4, 2, 4, 4))
        rate, tickets, draws = score.scores(choices, y, c)
        split = conflict.partition(choices, y, c, c)
        np.testing.assert_allclose(split.mean(-1), rate)
        raw = reference(
            choices, y, np.zeros(4, int), np.array([[[0.8275, 0.4], [0.4, 0.8275]]]), c
        )
        np.testing.assert_allclose(rate, raw)
        self.assertEqual(draws.shape, (2, 2, 30, 2, 4))
        self.assertEqual(tickets.shape, (2, 2, 30, 4, 2))

    def test_cost_and_direct_gates_are_distinct(self):
        r = np.full((2, 2, len(policy.HEADS), 2), 0.60)
        r[:, :, 0] = 0.63
        self.assertTrue(score.gates(r)["adopt"])
        for name, index in (("soft-ridge", 1), ("soft-pureRelation", 2)):
            v = r.copy()
            v[0, 1, policy.HEADS.index(name), 1] = 0.625
            verdict = score.gates(v)
            self.assertFalse(verdict["adopt"])
            self.assertFalse(verdict["gate"][0, 1, 1, index])

    def test_monte_carlo_and_leave_one_out(self):
        rng = np.random.default_rng(93)
        x = rng.random((2, 2, 30, 48, 2, 10))
        out = cluster.sensitivity(x.mean(-1), x.mean(-3), np.arange(48) // 8)
        np.testing.assert_allclose(out["leave"][..., 0], x[:, :, :, 8:].mean((3, 5)))
        self.assertEqual(out["gapSE"].shape, (2, 2, 2, 2))

    def test_even_one_inactive_flip_rejects(self):
        details = [{"live": [24, 0], "gap": 0, "ratio": 0.1}] * 2
        u = {
            "ordinary_choice": np.zeros((2, 3, 24, 2)),
            "ordinary_flipCount": np.zeros((2, 3)),
            "ordinary_maxLogit": np.zeros((2, 3)),
            "repair": np.ones((2, 6, 2, 4)),
        }
        restore.audit(details, u)
        u["ordinary_flipCount"][1, 1] = 1
        with self.assertRaises(ValueError):
            restore.audit(details, u)
