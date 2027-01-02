import unittest

import rtm_repair_memodaydory_nuthatchbird as t
import torch


class Grouped(unittest.TestCase):
    def test_profile(self):
        g, _, net, _ = t.r.init(42309900)
        profile = t.tie(net)
        x = t.r.rand(g, 3, 4, 8)
        compact = t.compact(net, x, -x, profile)
        self.assertTrue(
            torch.allclose(net.layer(x, 2), compact[0], rtol=0, atol=1.0e-10)
        )
        self.assertEqual(compact[1].shape, (3, 1, 8))
