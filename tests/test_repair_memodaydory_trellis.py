import unittest

import rtm_repair_memodaydory_trellis as a
import torch


class TrellisTest(unittest.TestCase):
    def test_different(self):
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.double)
        p = torch.ones(1, dtype=torch.double)
        right = a.c.policy(x, "F")
        wrong = a.c.policy(-x, "F")
        self.assertEqual(a.different([right, wrong], x, p, "F"), [0.0, 1.0])
        stop = a.c.policy(x * 0, "F")
        self.assertEqual(a.different([right, stop], x, p, "F"), [1.0, 0.5])

    def test_mandatory(self):
        x = torch.zeros(1, 4, dtype=torch.double)
        stop = a.c.policy(x, "F")
        ev = a.two_read_cost([stop, stop], x[:, 0] + 1, [x, x], "F")
        self.assertEqual(ev.tolist(), [[0.5, 0.5, 0, 63 / 128]])

    def test_swap(self):
        left = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        right = -left
        bias, delta = (left + right) / 2, (left - right) / 2
        self.assertTrue((bias - delta).equal(right))
        self.assertTrue((bias + delta).equal(left))
