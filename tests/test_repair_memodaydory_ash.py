import unittest

import rtm_repair_memodaydory_ash as a
import torch


class Ash(unittest.TestCase):
    def test_reveal(self):
        x = torch.zeros(2, 7, dtype=a.DT)
        y = torch.tensor([-1.0, 1.0], dtype=a.DT)
        action = torch.tensor([1, 4])
        v, tok = a.reveal(x, action, y)
        self.assertEqual(tok.tolist(), [5, 12])
        self.assertEqual(v.sum(1).tolist(), [-1, 1])
        self.assertFalse(x.any())
        with self.assertRaises(ValueError):
            a.reveal(v, action, y)
        with self.assertRaises(ValueError):
            a.reveal(x, torch.tensor([1, 5]), y)

    def test_mask(self):
        x = torch.zeros(1, 7, dtype=a.DT)
        x[0, 3] = 1
        score = torch.tensor([[0.0, 8, 7, 7, 6, 0, 0, 1, 0]], dtype=a.DT)
        self.assertEqual(a.decisions(score, x, 1)[0].item(), 2)
        self.assertEqual(a.decisions(score, x, 2)[0].item(), 0)
        self.assertEqual(a.decisions(score, x, 1)[1].item(), 2)

    def test_direct(self):
        s = a.t.make(1741198)
        c = a.initial(s, 2)
        step = (s, c, 0, torch.tensor([4, 5]), torch.ones(2, 6, dtype=a.DT))
        left = a.step(*step, "literal")
        right = a.step(*step, "direct")
        torch.testing.assert_close(left, right, rtol=0, atol=1e-10)
        self.assertTrue(torch.equal(left[1][0].state, right[1][0].state))

    def test_unused(self):
        s = a.t.make(1741197)
        w, b, r, bias = a.params(1741197)
        bias[0] = 1000
        x = torch.ones(2, 7, dtype=a.DT)
        x[0, 3:] = -1
        tr = a.trace(s, 4, x, "literal", (w, b, r, bias))
        for z in tr:
            torch.testing.assert_close(z[0], z[1])
