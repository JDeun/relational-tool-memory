"""Hand inputs for PENDULINE, independent of the registered Dory fixture."""

import math
import unittest

import rtm_repair_memodaydory_penduline as p
import torch


def scalar():
    q = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).repeat(1, 14, 1, 1)
    k = q.unsqueeze(2).repeat(1, 1, 3, 1, 1)
    v = q.new_zeros(1, 14, 3, 2, 2)
    g = q.new_zeros(1, 14, 2)
    beta = q.new_zeros(1, 14, 3, 2)
    # State entry (row 0, column 1) is 1 after token 4 and 3 before
    # restoration on token 5. All later innovations are zero.
    u = 1 / math.sqrt(1 + 1e-6)
    beta[:, 4:6, -1, 0] = 1
    v[:, 4, -1, 0, 1] = 1 / u
    v[:, 5, -1, 0, 1] = 2 / u + u
    return q, k, v, g, beta


def hand():
    q = torch.tensor(
        [[0.4, 0.3, -0.2], [0.25, -0.75, 0.3]], dtype=torch.float64
    ).repeat(2, 14, 1, 1)
    k = q.unsqueeze(2).repeat(1, 1, 3, 1, 1)
    k[:, 5:9, 1, 0] = q.new_tensor([0.1, -0.3, 0.9])
    v = q.new_tensor([[0.8, 0.3], [-0.5, 0.1], [0.2, 0.7], [0.1, 0.4]]).repeat(
        2, 14, 3, 1, 1
    )
    v[1, 6:10, -1, 0] = q.new_tensor([-0.6, 0.9])
    v[0, 8, 2, 0, 1] = 1.25
    g = q.new_full((2, 14, 4), -0.05)
    beta = q.new_full((2, 14, 3, 4), 0.5)
    return q, k, v, g, beta


class Fake:
    def __init__(self):
        self.args = hand()
        self.gdp = p.recurrent

    def layer(self, x, j):
        if j == 0:
            return x + self.gdp(*self.args).flatten(-2)
        if j == 1:
            return x + 0.2 * x.square()
        return x.cumsum(1)


class PendulineTest(unittest.TestCase):
    def test_row_major_ties(self):
        state = torch.tensor(
            [[[0.0, -2.0], [2.0, 0.0], [0.0, 1.0]]], dtype=torch.float64
        )
        index, shift = p.select(state, torch.ones_like(state), 1)
        self.assertEqual(index.tolist(), [1])
        self.assertEqual(shift.tolist(), [2])
        index, shift = p.select(state * 0, state, -1)
        self.assertEqual(index.tolist(), [0])
        self.assertEqual(shift.tolist(), [0])

    def test_after_third_before_query(self):
        args = scalar()
        for method in (p.matrix, p.expansion):
            for sign, expected in ((0, 3), (1, 1.5), (-1, 0.75)):
                trace = method(*args, sign)
                self.assertAlmostEqual(trace.state[0, 4, 0, 0, 1].item(), 1)
                self.assertAlmostEqual(trace.state[0, 5, 0, 0, 1].item(), expected)
                self.assertAlmostEqual(
                    trace.read[0, 5, 0, 1].item(), expected / math.sqrt(3 * (1 + 1e-6))
                )
                self.assertEqual(int((trace.choice != -1).sum()), 8 if sign else 0)
                self.assertEqual(trace.choice[0, 5].item(), 1 if sign else -1)
                torch.testing.assert_close(trace.state[:, 12], trace.state[:, 13])

    def test_grouped_direct(self):
        args = hand()
        before = tuple(x.clone() for x in args)
        clean = p.matrix(*args, 0)
        torch.testing.assert_close(clean.read, p.recurrent(*args), atol=1e-14, rtol=0)
        for sign in (-1, 0, 1):
            live = p.matrix(*args, sign)
            direct = p.expansion(*args, sign)
            torch.testing.assert_close(live, direct, atol=1e-14, rtol=0)
            self.assertTrue(torch.equal(live.state[:, :, 1:], clean.state[:, :, 1:]))
        self.assertTrue(p.same(before, args))

    def test_replay(self):
        net = Fake()
        result = p.summary([p.compare(net, net.args[0].new_zeros(2, 14, 8))])
        self.assertIs(net.gdp, p.recurrent)
        for key in (
            "choicesMatch",
            "otherHeadsAndPrefix",
            "withdrawn",
            "reapplied",
            "withinTolerance",
        ):
            self.assertTrue(result[key])
        self.assertEqual(result["contrasts"]["positiveVsNegative"]["last"], 2)
        self.assertEqual(result["selectionsPerSign"], 16)


if __name__ == "__main__":
    unittest.main()
