"""COPPER. Hand checks on small truth tables, without model parameters."""

import unittest

import rtm_repair_memodaydory_copper as c
import torch


class TestCopper(unittest.TestCase):
    def test_laplace(self):
        cues = torch.tensor([[0, 0], [0, 0], [0, 1], [1, 0]], dtype=torch.bool)
        need = torch.tensor([0, 1, 1, 0], dtype=torch.bool)
        self.assertEqual(c.posterior(cues, need).tolist(), [0.5, 2 / 3, 1 / 3, 0.5])

    def test_tie_skips(self):
        _, need, cues = c.panel(1)
        p = {"all": torch.full((8,), 0.5), "two": torch.full((4,), 0.5)}
        routes = c.masks(p, need, cues)
        self.assertFalse(routes["all"].any())
        self.assertFalse(routes["two"].any())

    def test_surface(self):
        _, need, cues = c.panel(1)
        w = c.weights(need, cues, 31)
        self.assertEqual(int(w[0]), 7 * 3)
        result = c.routing(w, cues[:, 2], need)
        self.assertEqual(
            result, {"choice": 0.5, "fp": 31 / 32, "fn": 31 / 32, "loss": 31 / 32}
        )

    def test_first_two(self):
        _, need, cues = c.panel(2)
        w = c.weights(need, cues, 1)
        self.assertEqual(c.rate(w, need ^ cues[:, 0]), 1 / 8)
        self.assertEqual(c.rate(w, need ^ cues[:, 1]), 1 / 4)
        self.assertEqual(c.rate(w, (need ^ cues[:, 0]) & (need ^ cues[:, 1])), 1 / 32)

    def test_weighted_bits(self):
        w = torch.tensor([1, 3])
        h = torch.tensor([[0.0], [2.0]], dtype=c.DT)
        scores = torch.tensor([[0.6, 0.5], [0.0, 0.75]], dtype=c.DT)
        out = c.changes(w, h, scores, h * 0, scores * 0)
        self.assertEqual(
            out,
            {
                "hidden": 0.75,
                "now": 0.25,
                "next": 1.0,
                "bit": 5 / 8,
                "pair": 1.0,
                "mse": 3,
            },
        )

    def test_never(self):
        _, need, cues = c.panel(1)
        w = c.weights(need, cues, 16)
        self.assertEqual(
            c.routing(w, torch.zeros_like(need), need),
            {"choice": 0, "fp": 0, "fn": 1, "loss": 0.5},
        )
