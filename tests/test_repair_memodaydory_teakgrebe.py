import unittest

import rtm_repair_memodaydory_teakgrebe as t
import torch


class Routing(unittest.TestCase):
    def test_physical(self):
        r = t.trial(103599001)
        self.assertEqual(r["counts"][:2], [256, 252])

    def test_restored(self):
        args, x = t.f.draw(103599002)
        x[:, :, 0] = 1 / 12
        y, a = t.circuit(args, x, 0.0)
        ref = t.f.circuit(args, x, 0.0, True)[0]
        torch.testing.assert_close(y, ref, atol=1e-11, rtol=0)
        torch.testing.assert_close(x, a, atol=1e-11, rtol=0)
