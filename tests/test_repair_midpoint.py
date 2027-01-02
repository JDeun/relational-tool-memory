"""Counterfactual first-inspection scores and midpoint invariants."""

import unittest

import numpy as np
import torch
from rtm_repair_midpoint_run import center
from rtm_repair_midpoint_score import evaluate, gates


class TestMidpoint(unittest.TestCase):
    def test_role_invariant_offset(self):
        f = torch.tensor(
            [[[2.0, 1.0, 3.0, 0.8, 6.0, 1.0], [-1.0, -3.0, 2.0, 0.2, -2.0, 1.0]]]
        )
        g = f.clone()
        g[..., :2] += 7.0
        g[..., 4] = g[..., 0] * g[..., 2]
        torch.testing.assert_close(center(f), center(g))
        torch.testing.assert_close(
            center(f),
            torch.tensor(
                [[[1.0, 0.0, 0.0, 0.8, 3.0, 0.0], [2.0, 0.0, 0.0, 0.2, 4.0, 0.0]]]
            ),
        )

    def test_only_remaining_change_matters(self):
        cases = np.array(list(np.ndindex(2, 2)))
        table = np.stack([cases[:, j, None] == cases[None, :, j] for j in (1, 0)])[None]
        a = {"family": np.zeros(48, dtype=int), "cases": cases}
        v = {
            "topic": np.arange(48) % 2,
            "rates": np.array([[0.5, 0.125, 0], [0.5, 0.125, 0.125]]),
        }
        law = np.zeros((64, 2))
        law[:, 1] = 1 / 64
        high = v["topic"][:, None, None] ^ cases[None, :, 0, None]
        choices = np.broadcast_to(high, (48, 4, 64))
        good = evaluate(a, v, table, law, choices)
        bad = evaluate(a, v, table, law, 1 - choices)
        np.testing.assert_allclose(good, 0.875)
        np.testing.assert_allclose(bad, 0.5)

    def test_all_criteria(self):
        mean = np.full((2, 2, 15), 0.5)
        mean[:, :, 0] = 0.51
        hits = np.full((2, 2, 15, 2), 12)
        pairs = np.zeros((2, 2, 15), int)
        pairs[:, :, 0] = 1
        self.assertTrue(gates(mean, hits, pairs).all())
        mean[1, 0, 1] = 0.52
        hits[0, 1, 0, 1] -= 2
        result = gates(mean, hits, pairs)
        self.assertFalse(result[1, 0, 3])
        self.assertFalse(result[0, 1, 1])
        self.assertTrue(result[0, 0].all())
