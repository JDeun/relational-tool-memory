import unittest

import rtm_repair_memodaydory_clipper as x
import torch


class ClipperTest(unittest.TestCase):
    def test_schedule(self):
        s = x.schedule()
        self.assertEqual(len(s), 15)
        self.assertEqual(len(set(s)), 15)
        self.assertEqual(len({k for _, k in s[::5]}), 3)

    def test_peak(self):
        d = x.metrics(305, list(range(1, 25)), [6, 12, 17])
        self.assertEqual([d[k] for k in ("median", "p95", "extra")], [12.5, 23, 11])
        with self.assertRaises(ArithmeticError):
            x.metrics(10, [2] * 24, [2, 3, 4])

    def test_amend(self):
        old = torch.zeros(18, 4, 2, 2, dtype=torch.long)
        new = x.amend(old)
        self.assertEqual((new.sum().item(), old.sum().item()), (16, 0))
        self.assertEqual(new[:, 0, 1, 0].sum(), 16)

    def test_grade(self):
        targets = torch.tensor([[[1, 0, 2, 3], [3, 1, 2, 1]]])
        out = torch.zeros((1, 4, 2, 3), dtype=torch.long)
        out[0, 0, 0, 1] = 2
        d = x.assess(out, targets)
        self.assertEqual(
            (d["F"], d["H"], d["J"], d["checks"], d["correctBits"]), (1, 4, 1, 1, 5)
        )

    def test_hash(self):
        a = torch.arange(12)
        self.assertEqual(x.digest(a), x.digest(a[:3], a[3:]))
        self.assertNotEqual(x.digest(a), x.digest(a.flip(0)))
