import unittest

import rtm_repair_memodaydory_bosun as b
import torch


class TestBosun(unittest.TestCase):
    def test_pack(self):
        code = torch.tensor([0, 1, 2, 3] * 4)
        packed = b.pack(code)
        self.assertEqual(packed.tolist(), [228] * 4)
        self.assertTrue(torch.equal(b.unpack(packed), code))

    def test_direct(self):
        pi = torch.tensor([[[1.0, 0, 0, 0]] * 7], dtype=torch.double)
        bank = b.u.Bank(pi, torch.tensor([[1.0] + [0.5] * 6]), b.u.table(pi, (0,)))
        x = torch.arange(4)
        code = b.low_risk(torch.eye(4, dtype=torch.double), bank, torch.zeros_like(x))
        self.assertEqual(code.tolist(), [0, 1, 1, 0])

    def test_branch(self):
        y = b.u.Truth(
            None,
            None,
            None,
            None,
            torch.tensor([[1, 1, 0], [0, 0, 1]]),
            torch.tensor([1, 3]),
        )
        q = torch.tensor([[[0.2, 0.8]] * 7, [[0.6, 0.4]] * 7], dtype=torch.double)
        prob = torch.tensor([[1.0] + [0.5] * 6] * 2)
        ids = torch.arange(2)
        r = b.Result(ids, q, prob)
        pol = b.plan(r, (1,))
        self.assertEqual(pol.pick.tolist(), [0, 0])
        row = b.metrics(r, pol, ids, y, torch.tensor([1, 1]), (1,))
        self.assertEqual(row["net32"].tolist(), [[32, 31, 32], [0, -1, 0]])
        self.assertAlmostEqual(row["brier"][0, 0].item(), 0.08)

    def test_joint(self):
        y = b.u.Truth(
            None, None, None, None, torch.tensor([[0, 0, 1]]), torch.tensor([3])
        )
        ids = torch.zeros(3, dtype=torch.long)
        z = torch.tensor([[0, 0, 0, 0, 0, 1, 3]] * 3)
        q = torch.nn.functional.one_hot(z, 4).double()
        r = b.Result(ids, q, torch.tensor([[1.0] + [0.5] * 6] * 3))
        pol = b.n.Plan(z, torch.tensor([0, 2, 3]))
        row = b.metrics(r, pol, ids, y, torch.tensor([0, 2, 0]), (0, 1))
        self.assertEqual(row["net32"].tolist(), [[32, -1, 32], [8, 7, 7], [32, -1, -1]])
        self.assertEqual(row["gain"].sum().item(), 0)

    def test_conditional(self):
        pi = torch.tensor([[[1.0, 0, 0, 0]] * 7], dtype=torch.double)
        bank = b.u.Bank(
            pi,
            torch.tensor([[1.0] + [0.5] * 6], dtype=torch.double),
            b.u.table(pi, (0,)),
        )
        ids = torch.zeros(4, dtype=torch.long)
        code = torch.arange(4)
        r = b.decode(bank, ids, code)
        pol = b.plan(r, (0,))
        report = b.conditional(r, pol, bank, ids, code)
        torch.testing.assert_close(
            report["expectedNet"][0],
            torch.tensor([1.0, 31 / 32, 1.0], dtype=torch.double),
        )
        self.assertEqual(report["expectedPair"].sum().item(), 12.0)

    def test_groups(self):
        group = torch.tensor([0, 0, 1, 1, 0])
        self.assertEqual(
            b.subtotal(group, torch.tensor([1, 1, -1, 0, 1])).tolist(), [3, -1]
        )


if __name__ == "__main__":
    unittest.main()
