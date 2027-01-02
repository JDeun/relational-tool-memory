"""Hand cases for query-aligned writes."""

import unittest

import rtm_repair_memodaydory_osprey as o
import torch


class OspreyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        o.ash.t.setup()
        cls.stack = o.ash.t.make(7109)
        cls.start = o.initial(cls.stack, 1)
        cls.write = torch.tensor([[1.0, 0.0, -1.0, 0.0, 2.0, 0.0]], dtype=o.DT)

    def test_output_only(self):
        self.assertEqual(o.recover(self.start).count_nonzero().item(), 0)
        token = torch.tensor([4])
        a, s = o.step(self.stack, self.start, -1, token, self.write)
        b, _ = o.step(self.stack, self.start, 2, token, self.write * 0)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(o.recover(s), self.write)

    def test_recovery_and_gradient(self):
        w = self.write.clone().requires_grad_()
        token = torch.tensor([5])
        a, s = o.step(self.stack, self.start, 2, token, w)
        b, d = o.step(self.stack, self.start, 2, token, w, True)
        self.assertIsNone(s.vector)
        self.assertIsNone(d.edited)
        torch.testing.assert_close(o.recover(s), w)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(s.edited[:, 3], s.caches[1].state[:, 3])
        self.assertTrue(
            torch.allclose(
                torch.autograd.grad(o.recover(s).sum(), w)[0], torch.ones_like(w)
            )
        )

    def test_final_edit_expires(self):
        args = (self.stack, self.start, 4, torch.tensor([4]))
        _, edited = o.step(*args, self.write)
        _, plain = o.step(*args, self.write * 0)
        args = (4, torch.tensor([5]), self.write * 0)
        after, _ = o.step(self.stack, edited, *args)
        expected, _ = o.step(self.stack, plain, *args)
        torch.testing.assert_close(after, expected, rtol=0, atol=0)
