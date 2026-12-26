"""The verifier sees hypotheses, never their original order or future data."""

import unittest

import numpy as np
import rtm_carry_online_budget_binding_context as study
import torch

from research.runtime.rtm_binding_trust import (
    BindingTrust,
    choose_binding,
    split_evidence,
)


class TestBindingTrust(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(
            48, 2, 8, generator=torch.Generator().manual_seed(771), dtype=torch.double
        )
        self.x[:, 0, 4:7] = torch.tensor([0.6, 0.08, 0.03], dtype=torch.double)

    def test_only_cause_binding_moves(self):
        x = study.alternatives(self.x)
        ctx, target = split_evidence(x)
        torch.testing.assert_close(ctx[1], ctx[0], rtol=0, atol=0)
        torch.testing.assert_close(ctx[2], ctx[0], rtol=0, atol=0)
        self.assertFalse(torch.equal(target[0], target[1]))
        layer = BindingTrust(self.x)
        base = layer(x)
        for shift in (1, 2):
            shifted = layer(x.roll(shift, 0))
            torch.testing.assert_close(shifted, base.roll(shift, 0))
        vs_off = BindingTrust(self.x, self.x.new_zeros(48, 2))
        off = vs_off(x, x.new_zeros(3, 48, 2))
        torch.testing.assert_close(base, off, atol=1e-10, rtol=1e-12)

    def test_balanced_ties_and_conservative_repair(self):
        score = self.x.new_tensor(
            [[0.0, 0.0, 0.0, 0.0], [0.0, -1.0, -30.0, 30.0], [0.0, -1.0, -30.0, -30.0]]
        )
        result = study.measures(score)
        np.testing.assert_allclose(result[0], [1 / 3, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(result[1], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(result[2], [1.0, 0.0, 1.0, 0.10])
        np.testing.assert_allclose(result[3], [0.0, 1.0, 0.0, -0.90])
        np.testing.assert_array_equal(choose_binding(score.T).numpy(), [0, 0, 0, 1])

    def test_row_independence(self):
        signal = self.x[:, 0, :2]
        layer = BindingTrust(self.x, signal)
        before = layer(self.x, signal)
        after = self.x.clone()
        after[-1, 0, 2] += 2
        torch.testing.assert_close(
            layer(after, signal)[:-1], before[:-1], atol=0, rtol=0
        )
        with self.assertRaises(ValueError):
            layer(self.x)
        invalid = self.x.clone()
        invalid[0, 0, 4] = 1.1
        with self.assertRaises(ValueError):
            split_evidence(invalid)

    def test_weighted_denominator(self):
        keys = [
            f"{e}/{s}/{p}"
            for e in ("usual", "shifted")
            for s in ("a", "b")
            for p in study.PHASES
        ]

        def panel(prob, score):
            route = {k: (np.array([[0]]), np.array([[prob]])) for k in keys}
            return study.aggregate(route, {"discriminative": np.array([[score]])})

        results = study.pool([panel(0.1, 1.0), panel(0.9, 0.0)])
        self.assertAlmostEqual(
            results["pooled/refresh"]["discriminative"]["forced"], 0.1
        )
