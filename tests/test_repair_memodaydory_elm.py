import unittest

import rtm_repair_memodaydory_elm as e
import torch


class Elm(unittest.TestCase):
    def test_explore(self):
        t = torch.zeros(9 * 2187, 5, dtype=e.DT)
        for i, (z, q, tok, _) in enumerate(e.batches(1, t, 1)[0]):
            self.assertTrue(bool((z[:, 3:].abs().sum(1) == i).all()))
            self.assertTrue(bool((q >= 0).all() and (q <= 1).all()))
            if i == 0:
                self.assertEqual(tok.unique().tolist(), [4])

    def test_step(self):
        s = e.ash.t.make(1743499)
        v = e.parameters(1743498)
        st = e.ash.initial(s, 3)
        d = torch.ones(3, 6, dtype=e.DT)
        for mode in ("v", "q"):
            args = (v, s, st, torch.tensor([4, 5, 6]), d, mode)
            a = e.evaluate(*args)
            b = e.evaluate(*args, exact=True)
            torch.testing.assert_close(a, b, rtol=0, atol=1e-10)

    def test_gradients(self):
        stack = e.ash.t.make(1743497)
        t = torch.zeros(9 * 2187, 5, dtype=e.DT)
        t[:, 1:] = 0.25
        rows = e.batches(27, t, 1)[0]
        for key in e.MODELS:
            v = [w.requires_grad_() for w in e.parameters(1743497)]
            loss = e.loss(v, stack, rows, key)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for p in v:
                self.assertGreater(float(p.grad.norm()), 0)

    def test_unseen(self):
        with self.assertRaises(ValueError):
            e.batches(33, torch.full((9 * 2187, 5), -1.0, dtype=e.DT), 1)
