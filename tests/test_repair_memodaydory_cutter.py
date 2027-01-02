import unittest

import rtm_repair_memodaydory_cutter as u
import torch
from rtm_repair_memodaydory_windward import channels


class TestCutter(unittest.TestCase):
    def setUp(self):
        self.log = u.Record(
            torch.tensor([[0, 0, 1, 1]]),
            torch.tensor([[[1, 0], [0, 1], [1, 0], [0, 0]]]),
            torch.tensor([2]),
        )

    def test_marginal(self):
        for modes in u.p.REQUESTS:
            b = u.bank(self.log, u.CONTEXT, modes)
            self.assertEqual(b.matrix.shape, (1, 7, 4, 2 ** len(modes)))
            self.assertLess((b.matrix.sum(-1) - 1).abs().max(), 1e-13)
            joint = b.prob[:, :, None] * b.posterior
            for k in range(1, 7, 2):
                torch.testing.assert_close(joint[:, k] + joint[:, k + 1], joint[:, 0])

    def test_reference(self):
        for mode in (0, 1):
            b = u.bank(self.log, u.CONTEXT, (mode,))
            record = list(
                zip(
                    self.log.c[0].tolist(), self.log.s[0, :, mode].tolist(), strict=True
                )
            )
            ref, _ = channels(record, 3)
            q = torch.tensor(ref, dtype=torch.double) / sum(ref[0])
            torch.testing.assert_close(q, b.posterior[0] * b.prob[0, :, None])

    def test_unused(self):
        b = u.bank(self.log, u.CONTEXT, (1,))
        other = self.log.s.clone()
        other[:, :, 0] ^= 1
        after = u.bank(self.log._replace(s=other), u.CONTEXT, (1,))
        torch.testing.assert_close(b, after, rtol=0, atol=0)

    def test_law(self):
        x = torch.eye(8, dtype=torch.double)[:, None]
        y = u.table(x, (0, 1)).argmax(-1)
        self.assertEqual(y[1, 0].tolist(), [0, 2, 3, 1])
        self.assertEqual(y[6, 0].tolist(), [3, 2, 0, 2])
        self.assertEqual(u.book()[1].tolist(), [7 / 64, 49 / 64, 1 / 64, 7 / 64])

    def test_risk(self):
        b = u.bank(self.log, u.CONTEXT, (0, 1))
        pre, both = u.risk(b)
        self.assertEqual(pre.shape, (1, 4, 4))
        e = 0
        for i in range(7):
            table = b.matrix[0, i]
            delta = table[1] - u.book()[3] @ table
            e += (delta @ delta).item() * b.prob[0, i].item() / (2 if i == 0 else 6)
        self.assertAlmostEqual(e, both[0, 1, 3].item())

    def test_moment(self):
        z = torch.arange(3).repeat_interleave(16)
        k = torch.tensor([1] * 16 + [2] * 16 + [3] * 16)
        events = torch.tensor([0] * 16 + [1] * 8 + [0] * 8 + [1] * 16)
        self.assertEqual(u.propensity(z, k, events).tolist(), [1.0, 1 - 18 / 28, 0.0])


if __name__ == "__main__":
    unittest.main()
