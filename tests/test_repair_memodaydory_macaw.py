import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_macaw as a
import torch


class LocalUpdates(unittest.TestCase):
    def test_self_effect_not_cross_or_intercept(self):
        table = torch.ones((3, 2, 2, 3), dtype=a.h.DT)
        table[:, :, 1] += 8
        own = torch.tensor([[1, -2], [3, 4], [5, -8]], dtype=a.h.DT)
        for c in range(3):
            table[c, :, 1, c] = 1 + 2 * own[c]
        original = a.h.Fit(
            table.reshape(12, 3),
            torch.eye(3, dtype=a.h.DT),
            torch.ones(3, dtype=a.h.DT),
            [],
        )
        variants = a.models(original)
        self.assertTrue(torch.equal(a.coefficients(variants["local"]), own))
        self.assertTrue(
            torch.equal(a.coefficients(variants["pooled"]), own.mean(0).expand_as(own))
        )
        self.assertFalse(bool(variants["pooled"].bias.any()))
        self.assertEqual(variants["local"].updates[0].tolist(), [-1, 0, 0])
        self.assertEqual(variants["local"].updates[3].tolist(), [-2, 0, 0])

    def test_single_observation_mutation(self):
        words = torch.tensor([[19, 11, 4, 3, 2, 5]])
        rows = a.flipped(words, [0, 3])
        self.assertEqual(rows.tolist(), [[19, 10, 4, 3, 2, 5], [19, 11, 4, 3, 3, 5]])
        self.assertEqual(words[0, 1].item(), 11)

    def test_analytic_known_odds(self):
        train_fit = (
            torch.zeros((12, 3), dtype=a.h.DT),
            torch.zeros(3),
            torch.zeros(2, dtype=a.h.DT),
        )
        words = torch.tensor([[19] + [1, 1, 1, 3, 3, 5, 5, 4, 6, 7, 8, 8, 8, 10, 10]])
        odds = a.direct(train_fit, words)["oracle"][0].exp()
        self.assertAlmostEqual(float(odds[0]), (13 / 3) ** 3 / 9)
        self.assertAlmostEqual(float(odds[1]), 13 / 3)
        self.assertAlmostEqual(float(odds[2]), 9 * (3 / 13) ** 3)

    def test_unrelated_suppression(self):
        fit = a.diagonal(torch.ones((3, 2), dtype=a.h.DT))
        words = torch.tensor([[16] + [1, 1, 1, 3, 3, 5, 5, 4, 6, 7, 8, 8, 8, 10, 10]])

        def fake(stack, tokens, idx, model):
            return a.h.read(model, a.h.sequential(tokens, model.updates))

        with patch.object(a, "protected", side_effect=fake):
            result = a.influence(None, words, None, fit, fake(None, words, None, fit))
        self.assertEqual(result["unrelated_changes"], 0)
        self.assertEqual(result["related"], 15)
        self.assertEqual(result["unrelated"], 30)
        self.assertEqual(result["related_changes"], 3)
        self.assertEqual(result["max_delta_error"], 0)

    def test_leave_one_network_out(self):
        y = torch.tensor([[1, 1, -1], [1, -1, -1]])
        old = torch.tensor([[1, -1, -1], [1, -1, 1]])
        a1 = a.comparison(y, old, y)
        a2 = a.comparison(old, y, y)
        values = a.aggregate([a1, a2])
        self.assertEqual(values["different"], 4)
        self.assertEqual(values["min_leave_one"], -2)
        self.assertEqual(values["joint_min_leave_one"], -2)

    def test_guard_rewrites_reports_then_ignores_noise(self):
        from types import SimpleNamespace

        stack = SimpleNamespace(prev=[None])
        idx = torch.tensor([0, 3, 7])
        words = torch.tensor(
            [[16] + [1, 1, 1, 3, 3, 5, 5, 4, 6, 7, 8, 8, 8, 10, 10] + [5] * 18]
        )
        fit = a.diagonal(
            torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=a.h.DT)
        )
        cache = a.h.k.g.cache.Cache(
            torch.zeros(1), torch.ones((1, 4, 3, 2), dtype=a.h.DT)
        )

        def shift(stack, old, word):
            return old._replace(state=old.state + 4)

        with (
            patch.object(a.h.k.t, "expand", return_value=cache),
            patch.object(a.m, "advance", side_effect=shift),
        ):
            logits = a.protected(stack, words, idx, fit)
        self.assertEqual(logits.tolist(), [[7, 3, -27]])
