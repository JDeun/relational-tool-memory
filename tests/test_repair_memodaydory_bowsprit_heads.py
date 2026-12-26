"""Hand cases for BOWSPRIT heads, with no model weights or task panels."""

import unittest

import rtm_repair_memodaydory_bowsprit_heads as heads
import torch


def f64(data):
    return torch.tensor(data, dtype=torch.float64)


class BowspritHeadsTest(unittest.TestCase):
    def test_association_and_simplex(self):
        raw = heads._reconstruct(f64([[1.1, 0.3, -0.4]]))
        torch.testing.assert_close(raw, f64([[0.9, 0.3, 0, -0.2]]))
        projected = heads._simplex(raw)
        torch.testing.assert_close(projected, f64([[0.8, 0.2, 0, 0]]))
        torch.testing.assert_close(heads._simplex(projected), projected)
        torch.testing.assert_close(heads.components(projected), f64([[0.8, 0.2, 0.2]]))

    def test_order_and_ties(self):
        p = torch.eye(4, dtype=torch.float64)
        roles = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]])
        expected = f64([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        for method in ("marginal", "gated", "map", "prior"):
            self.assertTrue(
                torch.equal(heads.decode(p, roles, method) > 0, expected > 0)
            )
        tied = f64([[0.25, 0.25, 0.25, 0.25]])
        self.assertTrue(torch.equal(heads.decode(tied, roles[:1], "map"), expected[:1]))
        self.assertFalse((heads.decode(tied, roles[:1], "marginal") > 0).any())

    def test_independent_queries(self):
        p = f64([[10, 7, 1, 6]]) / 24
        roles = torch.tensor([[0, 1]])
        torch.testing.assert_close(
            heads.decode(p, roles, "marginal"), f64([[10, -2]]) / 24
        )
        torch.testing.assert_close(heads.decode(p, roles, "gated"), f64([[14, 2]]) / 72)
        torch.testing.assert_close(heads.decode(p, roles, "prior"), f64([[18, 6]]) / 24)
        for method in ("marginal", "gated", "map", "prior"):
            value = heads.decode(p, roles, method)
            repeat = heads.decode(p, torch.tensor([[1, 1]]), method)
            self.assertTrue(torch.equal(repeat, value[:, [1, 1]]))

    def test_kernel_does_not_mix_rows(self):
        x = torch.zeros((3, 8, 8), dtype=torch.float64)
        x[:, 0, 0] = f64([1, -2, 0])
        torch.testing.assert_close(
            heads._kernel(x), f64([[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        )

    def test_weighted_softmax_equation(self):
        y = f64([[1, 1], [1, -1], [-1, -1]])
        inv, _, labels = heads._targets(y)
        torch.testing.assert_close(inv, f64([4, 2, 4]) / 3)
        torch.testing.assert_close(labels, f64([[1, 0, 0], [0, 1, 0], [0, 0, 0]]))
        # Identity feature matrix: the fitted dual is also the primal.
        coef = heads._joint(torch.eye(3, dtype=y.dtype), (0.1 * inv).diag(), labels)
        residual = (heads._probabilities(coef)[:, :3] - labels) / inv[
            :, None
        ] + 0.1 * coef
        self.assertLess(float(residual.abs().max()), 1e-8)

    def test_whole_tool_exclusion_and_full_validation_fit(self):
        # Interleave the tools. The two last queries duplicate the first
        # and second rows, so full-fit predictions can differ from cross-fit.
        x = torch.zeros((8, 8, 8), dtype=torch.float64)
        x[range(8), 0, [0, 1, 2, 3, 4, 5, 0, 1]] = 1
        tools = torch.tensor([8, 4, 8, 4, 8, 4])
        y = f64([[1, 1], [-1, 1], [1, -1], [1, 1], [-1, -1], [-1, -1]])
        initial = heads.fit(x, y, tools)
        altered = y.clone()
        altered[0] = f64([-1, 1])  # Also changes the global balance.
        changed = heads.fit(x, altered, tools)
        self.assertEqual(set(initial), {"raw", "projected", "joint"})
        for name, p in initial.items():
            self.assertEqual(p.shape, (8, 4))
            torch.testing.assert_close(p.sum(1), torch.ones(8, dtype=p.dtype))
            self.assertTrue(torch.equal(p[[0, 2, 4]], changed[name][[0, 2, 4]]))
            self.assertFalse(torch.equal(p[6], changed[name][6]))
            if name != "raw":
                self.assertTrue((p >= 0).all())
        torch.testing.assert_close(
            initial["joint"][:6], torch.full((6, 4), 0.25, dtype=y.dtype)
        )
        # K_train=I; weight of a hold example is 3/4, ridge is 1/10.
        self.assertAlmostEqual(float(heads.components(initial["raw"])[6, 0]), 15 / 17)
