import math
import unittest

import rtm_repair_memodaydory_hazelbayswift as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(402766001, 402766002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertTrue(all(len(v) == 12 for v in z["update"]["memory"]["x"]))
        self.assertEqual(len(z["bank"]), 8)

    def test_effect(self):
        check_incoming()
        l = torch.zeros(2, 6, 9, 2, 2, dtype=torch.double)
        c = l.new_tensor([0.3, 0.9] * 3)
        b = l.new_tensor([[0.8, 0.4] * 3, [0.4, 0.8] * 3])
        l[:, :, 0, 0, 0], l[:, :, 1, 0, 0] = c, 1 - c
        r = l.new_full((2, 6, 2, 10, 2), 0.1)
        r[:, :, 0, :, 0] = 0
        r[:, :, 0, 3, 0], r[:, :, 0, 0, 0] = b, 1 - b
        a = l.new_full((2, 6), 1 / 6)
        u, v = own.project_mixture(a, l, r)
        alpha = own.arena.norm(l.sum(2) * a[:, :, None, None], 1)
        mode = torch.ones(2, dtype=torch.long)

        class Fixed:
            def events(self, left, right, option):
                A, B = torch.zeros_like(left), torch.zeros_like(right)
                A[:, 0] = B[:, :, 3] = 1.0
                return A, B

        f = Fixed()
        delta, *_ = own.relation(f, mode, u, v, l, r, alpha)
        torch.testing.assert_close(delta[:, 0, 0], l.new_tensor([-0.06, 0.06]))
        mask = torch.zeros((2, 1, 10), dtype=torch.bool)
        tab = l.new_zeros((2, 1, 20, 4))
        for w in range(10):
            for i in (0, 1):
                tab[:, 0, 2 * w + i, int(i == int(w == 3))] = 1.0
        data = (
            None,
            l.new_ones((2, 5, 41)),
            None,
            l.new_ones((2, 1, 2, 10, 2)),
            mask,
            tab,
        )
        for dense in (False, True):
            for d, y in ((delta, [0.421, 0.5722]), (delta * 0, [0.4966] * 2)):
                x, z, _, ans = own.advance(
                    f,
                    data,
                    0,
                    torch.arange(2),
                    [math.log(7.0), 0.0, math.log(2 / 3), 0.0, 0.0, 0.0, 0.0],
                    u,
                    v,
                    mode,
                    d,
                    dense=dense,
                )
                torch.testing.assert_close(ans[:, 1], l.new_tensor([0.4, 0.4]))
                out = own.arena.base.answers(
                    x.sum(1).unsqueeze(2) * z, mask[:, 0], tab[:, 0]
                )
                torch.testing.assert_close(out[:, 1], l.new_tensor(y))
        real = own.Revision()
        for i in range(5):
            code = real.partition(u, v, mode * i, l, r, alpha)
            assert code.dtype == torch.int16
            d, *_ = own.relation(real, mode * i, u, v, l, r, alpha, code)
            if i == 1:
                self.assertEqual(code[:, 0, 0].tolist(), [1, 8])
                torch.testing.assert_close(d[:, 0, 0], l.new_tensor([0.06, 0.06]))
            self.assertTrue(torch.isfinite(d).all())
            if i == 0:
                self.assertEqual(float(d.abs().max()), 0)


arena = own.arena


def check_incoming():
    joint = torch.zeros((1, 9, 2, 10, 2), dtype=torch.double)
    for c in [3, 6]:
        joint[0, c, 0, 0, 0] = joint[0, c, 0, 3, 1] = 0.25
    mask = torch.zeros((1, 2, 10), dtype=torch.bool)
    tab = joint.new_zeros((1, 2, 20, 4))
    for w in range(10):
        for i in (0, 1):
            tab[:, :, 2 * w + i, int(i == int(w == 3))] = 1.0
    signs = joint.new_ones((1, 6, 41))
    signs[0, 2:6, 40] = joint.new_tensor([-1, 1, -1, 1])
    data = (None, signs, None, joint.new_ones((1, 2, 2, 10, 2)), mask, tab)

    def transition(x, t):
        edge = arena.base.switches(
            x.sum(3),
            x.new_tensor(0.7),
            x.new_tensor(0.7),
            signs[:, t + 2 : t + 5, 40].flip(-1),
        )[..., None, None]
        prior = x.new_tensor(arena.base.MASS)[None, :, None, None, None]
        raw = x.sum(1, keepdim=True)
        y = 0.9 * x + 0.1 * raw * prior
        moved = arena.state.redistribute(y, x.new_full((1, 2), 0.1), True)
        return moved * (1 - edge) + (moved * edge).flip(-1)

    def project(x):
        return x.sum(3), arena.norm(x.sum(1), 2)

    def prob(x):
        return float(arena.base.answers(x.sum(1), mask[:, 0], tab[:, 0])[0, 1])

    first = transition(joint, 0)
    src = project(joint)
    pair, wire = own.split_sources(
        data,
        0,
        torch.arange(1),
        [math.log(7.0), math.log(7.0), math.log(2 / 3), 0.0, 0.0, 0.0, 0.0],
        *src,
    )
    torch.testing.assert_close((pair.unsqueeze(4) * wire.unsqueeze(2)).sum(1), first)
    l, r = project(first)
    independent = l.unsqueeze(3) * r[:, None]
    assert abs(prob(first) - 0.58) < 1e-12 and abs(prob(independent) - 0.58) < 1e-12
    assert abs(prob(transition(first, 1)) - 0.3198625) < 1e-12
    assert abs(prob(transition(independent, 1)) - 0.5128) < 1e-12
    core = [math.log(7.0), math.log(7.0), math.log(2 / 3), 0.0, 0.0, 0.0, 0.0]
    a, b = project(joint)
    for t in range(2):
        a, b, _, _ = arena.step(data, t, torch.arange(1), core, a, b, False)
    assert abs(prob(a.unsqueeze(3) * b[:, None]) - 0.5128) < 1e-12
