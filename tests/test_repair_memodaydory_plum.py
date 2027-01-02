import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_plum as p
import torch


class PlumTest(unittest.TestCase):
    def test_unseen_order_and_shared_prediction(self):
        def trace(stack, site, tokens, change, direct):
            self.assertTrue(direct)
            tags = change[:, :1].expand_as(tokens)
            return None, torch.stack((tokens.double(), tags), dim=-1)

        delta = torch.tensor([[2], [3]], dtype=torch.float64)
        with (
            patch.object(p.s, "trace", trace),
            patch.object(p.g, "UNSEEN", ((5, 8), (5, 31))),
        ):
            out = p.logits(None, 2, delta, True)
        self.assertEqual(out["five"].tolist(), [[5, 2], [5, 3]])
        self.assertEqual(out["unseen"].tolist(), [[8, 2], [8, 3], [31, 2], [31, 3]])

    def test_feedback_uses_each_rows_own_history(self):
        def trace(stack, site, tokens, change, direct):
            self.assertTrue(direct)
            ids = tokens + change.long()
            return None, torch.nn.functional.one_hot(ids, 32).double()

        with patch.object(p.s, "trace", trace):
            path = p.rollout(None, 0, torch.tensor([[1.0], [2.0]]), True)
        self.assertEqual(
            path.argmax(-1).tolist(), [[6, 7, 8, 9, 10, 11], [7, 9, 11, 13, 15, 17]]
        )

    def test_first_divergence_and_direct_checks(self):
        clean = torch.zeros(3, 6, 2, dtype=torch.float64)
        literal = clean.clone()
        literal[0, 1:4, 1] = 1
        literal[2, 5, 1] = 1
        stats = p.compare_paths(clean, literal, literal)
        self.assertEqual(stats["literal"]["diverged"], 2)
        self.assertEqual(stats["direct"]["first_divergence"], [0, 1, 0, 0, 0, 1])
        for index, error in ((1, 1e-12), (0, 1e-5)):
            wrong = literal.clone()
            wrong[1, -1, index] = error
            with self.assertRaises(ArithmeticError):
                p.compare_paths(clean, literal, wrong)

    def test_reference_also_rounds_the_matrix(self):
        def write(base, op, moments, mode):
            shift = 1 if mode == "separate" else 2
            return moments.new_full((len(moments), 1), shift), None

        def trace(stack, site, tokens, change, direct):
            scores = change[:, :1].expand_as(tokens)
            return None, torch.stack((scores, torch.zeros_like(scores)), dim=-1)

        with (
            patch.object(p.l.f, "SITES", (0,)),
            patch.object(p.l, "MODES", ("absolute", "separate")),
            patch.object(p.l, "write", write),
            patch.object(p.s.a.t, "make", return_value=None),
            patch.object(p.s, "base", return_value=(None, None)),
            patch.object(p.s, "trace", trace),
        ):
            written, control = p.audit(0, torch.zeros(2, 4, dtype=torch.float64))
        self.assertEqual(written["segments"]["five"]["literal"]["max_abs"], 1)
        self.assertEqual(control["segments"]["unseen"]["literal"]["max_abs"], 0)
        self.assertEqual(control["rollout"]["literal"]["diverged"], 0)
