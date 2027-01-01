import unittest

import rtm_repair_memodaydory_plumstonecurlew as m
import torch


def paradox475():
    from fractions import Fraction as F

    prior = F(1, 5)

    def condition(p, a, b):
        mass = p * a + (1 - p) * b
        return mass, p * a / mass

    _, v = condition(prior, F(4, 5), F(1, 20))
    assert v == F(4, 5)
    zv, a = condition(v, F(2, 5), F(4, 5))
    zn, b = condition(prior, F(2, 5), F(4, 5))
    assert (zv, zn, a, b) == (F(12, 25), F(18, 25), F(2, 3), F(1, 9))

    def risk(p):
        return 2 * (a * (1 - p) ** 2 + (1 - a) * p * p)

    assert zv < zn and a > F(1, 2) > b
    assert risk(b) - risk(a) == 2 * (a - b) ** 2 == F(50, 81)


paradox475()


def toy_next475():
    from fractions import Fraction as F

    def answer(a, u):
        w = F(1, 40) + a * u / 2
        return w + (1 - w) * F(482, 1000)

    assert answer(1, F(1, 100)) == F(49754, 100000)
    assert answer(0, F(11, 100)) == F(49495, 100000)
    assert answer(F(1, 2), F(6, 100)) == F(50272, 100000)


toy_next475()


class Fork(unittest.TestCase):
    def test_replay(self):
        z = m.study(range(448166001, 448166002))
        self.assertLess(z["stream_error"], 1.0e-10)
        self.assertEqual(len(z["switch"]["fork_restored"]), 20)
        self.assertEqual(z["switch"]["method"], "fork")

    def test_boundary(self):
        # Unequal wire masses require conditional rather than plain averaging.
        x = torch.zeros(2, 2, 10, 2, dtype=torch.float64)
        x[0, 0, 0, 0] = 1.0
        x[1, 1, 2, 1] = 1.0
        table = m.step.return_table(torch.ones(2, 2, 28, 2, dtype=x.dtype))
        ab = m.step.compact473(table)
        rates = x.new_full((2, 3), 0.2)
        g = x.new_full((2,), 0.5)
        a = (x, ab, rates, g)
        b = (x.flip(0), ab * 0.5, rates * 0.5, g * 0.5)
        pi = x.new_tensor([[0.1, 0.9, 0.0], [0.2, 0.3, 0.5]])
        z = m.blend476((a, b, b), pi, table, False)
        self.assertAlmostEqual(z[1][0, 0, 0].item(), ab[0, 0, 0].item())
        m.close(z[1][:, :, 1], ab[:, :, 1])
        m.close(z[1][0, :, 2], ab[0, :, 2] * 0.5)
        m.close(z[0].flatten(1).sum(1), torch.ones_like(g))
        for j in range(3):
            p = torch.eye(3, dtype=x.dtype)[j].repeat(2, 1)
            state = m.blend476((a, b, b), p, table, False)
            m.close(state[0], (a, b, b)[j][0])
        # Last eligible merge and a history with no event.
        seq = []
        for t in range(20):
            event = torch.tensor([17 if t >= 17 else -1, -1])
            seq.append(
                (
                    x.new_ones(2, 3),
                    torch.zeros(2, 10, dtype=torch.bool),
                    x.new_full((2, 20, 4), 0.25),
                    torch.ones_like(x),
                    event,
                    -g,
                    -g,
                    (a, b, b),
                    x.new_ones(2, 3),
                    x.new_full((2, 3, 4), 0.25),
                )
            )
        ans, _, trace = m.path476(
            (table, seq), x.new_zeros(4, 3), m.init(60), record=True
        )
        self.assertTrue(
            torch.equal(trace[1, :, :40], x[1].flatten()[None].expand(20, 40))
        )
        self.assertTrue(
            torch.equal(trace[0, :18, :40], x[0].flatten()[None].expand(18, 40))
        )
        self.assertFalse(torch.equal(trace[0, 18, :40], x[0].flatten()))
        m.close(ans, x.new_full((2, 20, 4), 0.25))
