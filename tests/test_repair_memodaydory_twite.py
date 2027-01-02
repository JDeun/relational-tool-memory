"""Independent small hand examples for TWITE."""

import math
import unittest

import rtm_repair_memodaydory_twite as t
import torch


def diagonal():
    q = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).repeat(1, 14, 1, 1)
    k = q.unsqueeze(2).repeat(1, 1, 3, 1, 1)
    k[:, 4, 2, 0] = q.new_tensor([0.0, 1.0, 0.0])
    v = q.new_zeros(1, 14, 3, 2, 2)
    beta = q.new_zeros(1, 14, 3, 2)
    beta[:, 4, 1:, 0] = 1
    v[:, 4, 1, 0, 0] = math.sqrt(1 + 1e-6) / 32
    v[:, 4, 2, 0, 1] = math.sqrt(1 + 1e-6) / 16
    g = q.new_zeros(1, 14, 2)
    g[:, 5, 0] = math.log(0.5)
    return q, k, v, g, beta


def grouped():
    q = torch.tensor([[0.0, 1.0, 0.0], [-0.2, 0.5, -0.1]], dtype=torch.float64).repeat(
        2, 14, 1, 1
    )
    k = q.unsqueeze(2).repeat(1, 1, 3, 1, 1)
    k[:, :, 1, 0] = q.new_tensor([0.4, -0.6, 0.5])
    k[1, 7:11, 0, 0] = q.new_tensor([0.2, 0.4, 0.6])
    v = q.new_tensor([[0.1, 0.6], [-0.5, 0.25], [0.25, 0.75], [-0.5, -0.25]]).repeat(
        2, 14, 3, 1, 1
    )
    v[:, 4, 0, 0] = q.new_tensor([1.0, -1.0])
    v[0, 9, 1, 0] = q.new_tensor([0.7, 0.1])
    beta = q.new_full((2, 14, 3, 4), 0.65)
    g = q.new_full((2, 14, 4), -0.3)
    return q, k, v, g, beta


class HandNet:
    def __init__(self):
        self.gdp = t.recurrent
        self.inputs = grouped()

    def layer(self, x, j):
        if j == 0:
            return x + self.gdp(*self.inputs).flatten(-2)
        return x.relu().square() + x if j == 1 else x.cumsum(1)


class TwiteTest(unittest.TestCase):
    def test_singular_values(self):
        data = torch.zeros((3, 3, 2), dtype=torch.float64)
        data[1, 1, 1] = 3
        data[1, 0, 0] = t.TOL / 2
        data[2, 0, 0] = 3
        data[2, 1, 1] = 4
        stats = t.rank_stats(data)
        self.assertEqual(stats["ranks"], [1, 1, 1])
        self.assertAlmostEqual(stats["residualMean"], (3 + t.TOL / 2) / 3, places=14)
        self.assertEqual(stats["residualMax"], 3)
        split = t.merge([t.rank_stats(data[:1]), t.rank_stats(data[1:])])
        self.assertEqual(split, stats)

    def test_two_columns_after_updates(self):
        args = diagonal()
        for method in (t.matrix, t.expansion):
            for sign in (0, 1, -1):
                result = method(*args, sign)
                before = args[0].new_tensor([[1 / 32, 0], [0, 1 / 16], [0, 0]])
                shift = (
                    sign
                    * args[0].new_tensor([[math.tanh(1), 0], [0, math.tanh(2)], [0, 0]])
                    / 4
                )
                torch.testing.assert_close(result.state[0, 4, 0], before)
                torch.testing.assert_close(result.change[0, 5], shift)
                torch.testing.assert_close(result.state[0, 5, 0], before / 2 + shift)
                torch.testing.assert_close(
                    result.read[0, 5, 0],
                    (before / 2 + shift)[0] / math.sqrt(3 * (1 + 1e-6)),
                )
                self.assertFalse(result.change[:, :5].any())
                self.assertFalse(result.change[:, 13:].any())

    def test_independent_dot(self):
        args = grouped()
        before = tuple(x.clone() for x in args)
        clean = t.matrix(*args, 0)
        torch.testing.assert_close(clean.read, t.recurrent(*args), atol=1e-14, rtol=0)
        for sign in (0, 1, -1):
            live = t.matrix(*args, sign)
            direct = t.expansion(*args, sign)
            torch.testing.assert_close(live, direct, atol=t.TOL, rtol=0)
            self.assertTrue(torch.equal(clean.state[:, :, 1:], live.state[:, :, 1:]))
        self.assertTrue(t.same(before, args))

    def test_replay(self):
        net = HandNet()
        result = t.summary([t.compare(net, net.inputs[0].new_zeros(2, 14, 8))])
        self.assertIs(net.gdp, t.recurrent)
        for key in ("otherHeadsAndPrefix", "withdrawn", "reapplied", "withinTolerance"):
            self.assertTrue(result[key])
        self.assertEqual(result["combined"]["count"], 32)
        self.assertEqual(result["contrasts"]["positiveVsNegative"]["last"], 2)


if __name__ == "__main__":
    unittest.main()
