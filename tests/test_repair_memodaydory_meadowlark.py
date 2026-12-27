import unittest

import rtm_repair_memodaydory_meadowlark as m
import torch


class Early(unittest.TestCase):
    def test_direction(self):
        basis = torch.eye(8, dtype=m.g.D)
        f = m.c.t.Basis(basis[:2], basis[0])
        x = torch.stack((basis[2], -basis[2]))[None, :, :]
        est = m.fit(x, f, torch.tensor([-1.0], dtype=m.g.D))
        torch.testing.assert_close(est.abs(), basis[2])

    def test_bounds(self):
        d = m.c.w.a.Inputs(torch.zeros(3, 2, 8, dtype=m.g.D), None)
        v = torch.tensor([[1.0, 1.0], [-1.0, -1.0], [1.0, -2.0]], dtype=m.g.D)
        pred, need = m.selective(d, torch.eye(8, dtype=m.g.D)[2], m.y.PRIOR, v)
        self.assertEqual(need.tolist(), [False, False, True])
        self.assertEqual(pred.tolist(), [True, False, False])

    def test_stop(self):
        v = torch.eye(8, dtype=m.g.D)[3] * 4

        class Easy:
            n = 0

            def __call__(self):
                self.n += 1
                return 1, torch.stack((v, v))

        record, ref = m.sample(Easy(), v)
        self.assertEqual(len(record.setting), 1)
        self.assertEqual(len(ref.setting), 32)
        self.assertTrue(m.c.w.b.restored(record, m.corrupt(m.corrupt(record))))
