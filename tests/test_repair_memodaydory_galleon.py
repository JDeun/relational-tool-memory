import unittest

import rtm_repair_memodaydory_galleon as g
import torch


class GalleonTest(unittest.TestCase):
    def test_support(self):
        grid = g.grid()
        self.assertEqual(grid.shape, (1287, 6))
        self.assertEqual(len(grid.unique(dim=0)), 1287)
        self.assertTrue((grid.sum(1) == 1).all())

    def test_pairing(self):
        x = torch.tensor([[[[1, 0], [1, 1]], [[1, 1], [1, 1]], [[1, 0], [0, 1]]]])
        r = g.history(x)
        self.assertEqual(r.tolist(), [[0, 0, 0, 0, 1, 1, 1, 0, 0]])

    def test_projection(self):
        weights = g.emission()
        m = g.statistics(weights)
        torch.testing.assert_close(
            m[:, 0], m.new_tensor([-1.0, -1.0, 0.0, 0.0, 1.0, 1.0])
        )
        torch.testing.assert_close(m[:, 1], m.new_tensor([-1.0, 1.0] * 3))
        torch.testing.assert_close(m[:, 2], m.new_full((6,), -0.5))
        torch.testing.assert_close(m[:, 3], m.new_zeros(6))
        together = g.statistics(weights[[0, 5]].mean(0, keepdim=True))
        self.assertAlmostEqual(float(together[0, 3]), 1.0)

    def test_neutral(self):
        x = g.population(torch.zeros(1, 9, dtype=g.DT))
        torch.testing.assert_close(x, x.new_full((1, 6), 1 / 6))

    def test_equivalent(self):
        net = g.network(4482)
        mem = g.memory(net, g.statistics(g.emission()))
        theta = 0.3 * torch.arange(148, dtype=g.DT).cos()
        out = g.estimate(net, mem, theta, "matrix")
        for pred in (
            g.estimate(net, mem, theta, "matrix", True),
            g.estimate(net, mem, theta, "exact"),
        ):
            torch.testing.assert_close(out, pred, rtol=0, atol=1e-11)
        self.assertGreater((out - g.estimate(net, mem, theta, "remove")).abs().max(), 0)
        self.assertTrue(g.write(mem, theta).equal(-g.write(mem, theta, "reverse")))


if __name__ == "__main__":
    unittest.main()
