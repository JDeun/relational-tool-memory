"""Small exact examples only. No model fixture or formal length sweep."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_winch as winch


@unittest.skipIf(torch is None, "requires torch")
class Winch(unittest.TestCase):
    def setUp(self):
        self.h = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]], dtype=torch.float64)
        self.up = self.h.new_tensor([[1, 0], [1, 0]])
        self.down = self.h.new_tensor([[3, 1], [9, 0]])
        self.banks = (torch.tensor([0]), torch.tensor([1]))
        self.w = self.h.new_tensor([1, 0, 0, 0])

    def test_normalized_contrast_counterexample(self):
        args = (self.h, self.h, self.up, self.down, self.banks, self.w)
        result = winch.compare(*args)
        self.assertEqual(result["contrastStrictReversals"], 1)
        self.assertEqual(result["signMismatches"], 0)
        raw, score, _ = winch.full(*args)
        self.assertEqual(result["pooledContrastSignMismatches"], 0)
        torch.testing.assert_close(winch.pooled(*args), score, atol=1e-14, rtol=0)
        # The two pooled means are (2, 4.5) and (1, 0). Their numerators
        # have the opposite order to their normalized first coordinates.
        self.assertEqual(raw[:, 0].tolist(), [2, 1])
        self.assertLess(score[0, 0], score[1, 0])
        # Remove a component invisible to both folded vectors: identical
        # installed coefficients, different normalized score.
        alt = self.down.clone()
        alt[1, 0] = 0
        torch.testing.assert_close(
            winch.install(self.down, self.w), winch.install(alt, self.w)
        )
        raw2, score2, _ = winch.full(self.h, self.h, self.up, alt, self.banks, self.w)
        torch.testing.assert_close(raw, raw2)
        self.assertNotEqual(float(score[0, 0]), float(score2[0, 0]))

    def test_last_only_and_zero(self):
        h = self.h[:, :1]
        w = h.new_tensor([2, -1, 3, 4])
        args = (h, h, self.up, self.down, self.banks, w)
        raw, score, _ = winch.full(*args)
        torch.testing.assert_close(winch.pooled(*args), score, atol=1e-14, rtol=0)
        self.assertEqual(winch.compare(*args)["pooledContrastBoundary"], 1)
        # Both channels contribute to the last residual (5,9) in both banks.
        self.assertEqual(raw[:, 0].tolist(), [52, 52])
        self.assertEqual(winch.compare(*args)["maxNumeratorError"], 0)
        zero = winch.compare(h, h, self.up, self.down, self.banks, w * 0)
        self.assertEqual(zero["zeroScores"], 2)
        self.assertEqual(zero["pooledScoreBoundary"], 2)
        self.assertEqual(zero["pooledContrastBoundaryMismatches"], 0)
        self.assertEqual(zero["zeroNorms"], 0)
        empty = winch.compare(h * 0, h * 0, self.up, self.down, self.banks, w)
        self.assertEqual(empty["zeroNorms"], 2)
        self.assertEqual(empty["signMismatches"], 0)

    def test_two_tokens_and_budget(self):
        h = self.h.new_tensor([[[2, 0], [1, 0]]])
        w = h.new_tensor([1, -1, 2, 3])
        self.assertEqual(
            winch.compare(h, h, self.up, self.down, self.banks, w)["signMismatches"], 0
        )
        budget = winch.projection_budget(2, 5, 1, [1, 3])
        self.assertEqual(
            budget["projectionMACByRetainedTokens"]["1"]["pooledTwoBanks"], 20
        )
        self.assertEqual(budget["installationMAC"], 20)
        self.assertEqual(
            budget["projectionMACByRetainedTokens"]["3"],
            {
                "full": 60,
                "oneBank": 28,
                "twoBanksSharedLast": 36,
                "directTwoBanks": 18,
                "pooledTwoBanks": 32,
            },
        )

    def test_many_tokens_and_sign_boundary(self):
        h = self.h.new_tensor([[[2, 1], [-1, 1], [3, -1], [1, 2], [2, 1]]])
        x = h / 2
        w = self.h.new_tensor([1, 2, 3, -1])
        args = (h, x, self.up, self.down, self.banks, w)
        _, score, _ = winch.full(*args)
        torch.testing.assert_close(winch.pooled(*args), score, atol=1e-14, rtol=0)
        report = winch.compare(*args)
        self.assertLess(report["maxPooledScoreError"], 1e-14)
        self.assertLess(report["maxPooledContrastError"], 1e-14)
        self.assertEqual(report["pooledScoreOutsideMismatches"], 0)
        tiny = self.h.new_tensor([winch.TOL, -1e-13, 1.0])
        changed = self.h.new_tensor([0, 1e-13, 1.0])
        stats = winch._audit(tiny, changed, "Score")
        self.assertEqual(stats["pooledScoreBoundary"], 2)
        self.assertEqual(stats["pooledScoreBoundaryMismatches"], 2)
        with self.assertRaises(ArithmeticError):
            winch._audit(tiny, -tiny, "Score")
