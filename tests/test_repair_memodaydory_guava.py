import unittest
from math import log
from unittest.mock import patch

import rtm_repair_memodaydory_guava as guava
import torch


class GuavaTests(unittest.TestCase):
    def test_forward_kl_clean_margins_and_tie_break(self):
        clean = torch.tensor([[0, log(3)], [log(2), 0]], dtype=torch.float64)
        literal = clean.clone()
        literal[0, 1] = 0
        result = guava.compare(clean, literal, literal)
        self.assertEqual(result["count"], 2)
        self.assertAlmostEqual(result["min_clean_margin"], log(2))
        self.assertEqual(result["literal"]["flips"], 1)
        self.assertAlmostEqual(result["literal"]["max_flipped_margin"], log(3))
        self.assertAlmostEqual(result["literal"]["max_abs"], log(3))
        expected = (0.25 * log(0.5) + 0.75 * log(1.5)) / 2
        self.assertAlmostEqual(result["literal"]["mean_kl"], expected)
        self.assertTrue(result["literal_vs_direct"]["agree"])

    def test_direct_agreement_checks_both_token_and_logits(self):
        clean = torch.zeros(1, 2, dtype=torch.float64)
        for values in ([0, 1e-12], [1e-3, 0]):
            direct = torch.tensor([values], dtype=torch.float64)
            result = guava.compare(clean, clean, direct)
            self.assertFalse(result["literal_vs_direct"]["agree"])
            self.assertEqual(result["literal"]["mean_kl"], 0)
            self.assertIsNone(result["literal"]["max_flipped_margin"])

    def test_path_order_and_shared_prefix(self):
        def trace(stack, site, tokens, change, direct):
            self.assertTrue(direct)
            tags = change[:, :1].expand_as(tokens)
            return None, torch.stack((tokens.double(), tags), dim=-1)

        changes = torch.tensor([[1], [2]], dtype=torch.float64)
        with (
            patch.object(guava.s, "trace", trace),
            patch.object(guava, "UNSEEN", ((5, 8), (5, 31))),
        ):
            out = guava.logits(None, 0, changes, direct=True)
        self.assertEqual(out["five"].tolist(), [[5, 1], [5, 2]])
        self.assertEqual(out["next"][:, 0].tolist(), [6, 6, 7, 7])
        self.assertEqual(out["third"][:, 0].tolist(), [7, 7, 6, 6])
        self.assertEqual(out["unseen"].tolist(), [[8, 1], [8, 2], [31, 1], [31, 2]])
