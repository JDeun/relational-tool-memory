import unittest

import rtm_repair_memodaydory_kagu as k
import torch


class Invert(unittest.TestCase):
    def test_zero(self):
        with self.assertRaises(ValueError):
            k.recover(torch.zeros(1), torch.ones(1))

    def test_value(self):
        x = torch.tensor([1.0, 2.0, -3.0], dtype=k.DT)
        z = torch.tensor([1.0, 8.0, 3.0], dtype=k.DT)
        torch.testing.assert_close(k.recover(-k.normalized(x, z), x), z)

    def test_agree(self):
        d = k.h.draw(358311, -1, 12, 28)
        stress = k.stress(d, -1)
        p = k.b.reports(stress.words)[:, 12:]
        self.assertTrue(bool((p[:, :, 0] != p[:, :, 1]).all()))
        self.assertTrue(torch.equal(d.words[:, :14], stress.words[:, :14]))

    def test_single(self):
        stack = k.t.make(358312)
        d = k.h.draw(358313, 1, 2, 28, 1)
        f = k.h.capture(stack, d.words).rows[0]
        m = k.b.start(d.words)
        z = torch.ones(2, 2, dtype=k.DT)
        score = k.h.physical(stack.nets[1], f.state, f.origin, f.gate, z, m)
        v = k.normalized(k.h.reduced(z, m), k.energy(stack.nets[1], f, z))
        torch.testing.assert_close(score, v, atol=1e-10, rtol=0)
