import unittest

import rtm_repair_memodaydory_foxtailmeadowauk as m
import torch


def delayed475():
    from fractions import Fraction as F

    # Synthetic example separate from service results; one visible wire.
    x = [F(v, 100) for v in (33, 24, 22, 21)]
    z = [F(v, 100) for v in (27, 30, 28, 15)]

    def visible(v, mask):
        return [sum(v[2 * s + (b ^ (mask * s))] for s in (0, 1)) for b in (0, 1)]

    def move(v, r):
        return [(1 - r) * p + r * v[j ^ 1] for j, p in enumerate(v)]

    def future(v, r):
        return visible(move(move(v, r), r), 1)

    assert visible(x, 0) == visible(z, 0) == [F(11, 20), F(9, 20)]
    assert sum(x[:2]) == sum(z[:2])
    assert visible(x, 1)[0] == F(54, 100) and visible(z, 1)[0] == F(42, 100)
    assert future(x, F(42, 100))[0] == F(501024, 1000000)
    assert future(z, F(42, 100))[0] == F(497952, 1000000)
    for k in range(101):
        r = F(k, 100)
        assert future(x, r)[0] - future(z, r)[0] == F(12, 100) * (1 - 2 * r) ** 2
        assert visible(move(x, r), 0) == visible(move(z, r), 0)
    return True


class One(unittest.TestCase):
    def test_replay(self):
        z = m.study(range(446166001, 446166002))
        self.assertTrue(z["stream_error"] < 1.0e-10)
        self.assertEqual(len(z["switch"]["one_restored"]), 20)
        m.close(
            torch.tensor(z["predictions"]["zero_a475"], dtype=torch.float64),
            torch.tensor(z["predictions"]["conditional473"], dtype=torch.float64),
        )

    def test_transfer(self):
        self.assertTrue(delayed475())
        mask = torch.arange(20).view(2, 10) % 2 == 1
        x = torch.arange(80, dtype=torch.float64).reshape(2, 2, 10, 2)
        x[0, :, 2] = 0
        x = m.normalize475(x)
        w = m.init(60).requires_grad_()
        z = m.write_a475(x, x.flip(-2), mask, None, w, "live")
        self.assertGreater((z - x).abs().max().item(), 1.0e-7)
        self.assertTrue(z.min() >= 0)
        m.close(m.equiv475(z, mask).sum(1).detach(), m.equiv475(x, mask).sum(1))
        m.close(z.sum(3).detach(), x.sum(3))
        z.square().sum().backward()
        self.assertTrue(torch.isfinite(w.grad).all() and w.grad.norm() > 0)
        self.assertTrue(torch.equal(x, m.write_a475(x, x, mask, None, w, "live")))
