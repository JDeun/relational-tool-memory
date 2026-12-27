"""Small manually chosen examples only."""

import unittest

import rtm_repair_memodaydory_stonechat as s
import torch


def hand():
    q = torch.tensor([[0.8, 0.6], [0.4, -0.7]], dtype=torch.float64).repeat(1, 14, 1, 1)
    k = q.unsqueeze(2).repeat(1, 1, 2, 1, 1)
    k[:, 4, -1, 0] = q.new_tensor([-0.5, 0.1])
    v = q.new_tensor([[0.6, 0.3], [-0.25, 0.75], [0.3, 0.2], [0.1, -0.2]]).repeat(
        1, 14, 2, 1, 1
    )
    v[:, 4, -1, :2] += 1
    v[:, 6, -1, :2] *= -1
    g = q.new_full((1, 14, 4), -0.15)
    beta = q.new_full((1, 14, 2, 4), 0.65)
    return q, k, v, g, beta


class Fake:
    def __init__(self):
        self.gdp = s.recurrent
        self.args = hand()

    def layer(self, x, j):
        if j == 0:
            return x + self.gdp(*self.args).flatten(-2)
        if j == 1:
            return x + 0.1
        return x.cumsum(1)


class StonechatTest(unittest.TestCase):
    def test_write(self):
        q, k, v, *_ = hand()
        key, value, choice = s.change(k, v, 5, q.new_tensor([[-1.0, 1.0]]), 1)
        self.assertEqual(choice.tolist(), [[0, -1]])
        torch.testing.assert_close(key[0, 0], q.new_tensor([1.05, 0.55]))
        self.assertTrue(torch.equal(key[:, 1], k[:, 5, -1, 1]))
        expected = v[:, 5, -1].clone()
        expected[:, :2, 0] -= 0.5
        torch.testing.assert_close(value, expected)
        _, _, zero = s.change(k, v, 5, q.new_zeros(1, 2), -1)
        self.assertEqual(zero.tolist(), [[0, -1]])

    def test_dot(self):
        args = hand()
        plain = s.trace(*args, 0)
        torch.testing.assert_close(plain.read, s.recurrent(*args), atol=1e-14, rtol=0)
        for sign in (1, -1):
            matrix = s.trace(*args, sign)
            direct = s.trace(*args, sign, True)
            torch.testing.assert_close(matrix, direct, atol=1e-14, rtol=0)
            self.assertTrue(torch.equal(plain.state[:, :, 2:], matrix.state[:, :, 2:]))
            self.assertTrue(torch.equal(plain.state[:, :5], matrix.state[:, :5]))
            self.assertFalse(torch.equal(plain.state[:, 5], matrix.state[:, 5]))
            self.assertEqual(int(matrix.choice[:, :, 1].count_nonzero()), 8)
            ends = s.trace(*args, sign, ends=True)
            self.assertEqual(ends.choice[0, :, 1].nonzero().flatten().tolist(), [5, 12])

    def test_mixed_rows_and_frozen_selector(self):
        args = tuple(x.repeat_interleave(2, 0) for x in hand())
        frozen = torch.zeros_like(args[2][:, :, 0])
        frozen[1, ..., 1] = -1
        before = tuple(x.clone() for x in args)
        result = s.trace(*args, 1, frozen=frozen)
        self.assertEqual(result.choice[:, 6].tolist(), [[0, 1], [1, -1]])
        direct = s.trace(*args, 1, True, frozen=frozen)
        torch.testing.assert_close(result, direct, atol=1e-14, rtol=0)
        self.assertTrue(s.same(before, args))

    def test_compare(self):
        net = Fake()
        rows = s.compare(net, net.args[0].new_zeros(1, 14, 8))
        self.assertIs(net.gdp, s.recurrent)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertLess(row["maxError"], 1e-12)
            for key in ("choicesMatch", "untouched", "withdrawn", "reapplied"):
                self.assertTrue(row[key])


if __name__ == "__main__":
    unittest.main()
