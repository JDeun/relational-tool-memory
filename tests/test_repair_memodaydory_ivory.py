"""Hand checks of IVORY's temporary write, literal recurrence and state audit."""

import unittest

import rtm_repair_memodaydory_ivory as i
import torch


class TestIvory(unittest.TestCase):
    def setUp(self):
        self.q = torch.tensor([[[0.0, 2.0, 0.0], [1.0, 0.0, 1.0]]], dtype=torch.float64)
        self.delta = torch.tensor([[[3.0, -2.0], [0.0, 1.0]]], dtype=torch.float64)
        self.state = torch.arange(12, dtype=torch.float64).reshape(1, 2, 3, 2)

    def test_dot(self):
        written = i.inject(self.state, self.q, self.delta)
        torch.testing.assert_close(
            i.read(written, self.q), i.read(self.state, self.q) + self.delta
        )

    def test_temporary(self):
        saved = self.state.clone()
        written = i.inject(self.state, self.q, self.delta)
        self.assertTrue(torch.equal(saved, self.state))
        self.assertTrue(torch.equal(saved[:, 0, 0], written[:, 0, 0]))

    def test_zero_rejected(self):
        self.q[:, 0] = 0
        with self.assertRaises(ArithmeticError):
            i.inject(self.state, self.q, self.delta)

    def test_only_final(self):
        q = self.q[:, None, :1].expand(1, 2, 1, 3)
        k = q.unsqueeze(2)
        v = self.delta[:, None, None].expand(1, 2, 1, 2, 2)
        g = q.new_zeros(1, 2, 2)
        b = q.new_ones(1, 2, 1, 2) / 2
        out = i.literal(self.delta)(q, k, v, g, b)
        ref = i.f.g.recurrent(q, k, v, g, b)
        torch.testing.assert_close(out[:, 0], ref[:, 0])
        torch.testing.assert_close(out[:, 1], ref[:, 1] + self.delta)

    def test_tail_only(self):
        clean = i.cache.Cache(self.q, self.state)
        saved = clean._replace(tail=self.q + 1)
        checks = i.compare([clean, clean, saved], [clean] * 3)
        self.assertEqual(sum(v["rows"] for v in checks.values()), 1)
        self.assertEqual(checks["tail4"]["rows"], 1)


if __name__ == "__main__":
    unittest.main()
