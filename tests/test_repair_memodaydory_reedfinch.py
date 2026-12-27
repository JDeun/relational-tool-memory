import unittest

import rtm_repair_memodaydory_reedfinch as t
import torch


class Streaming(unittest.TestCase):
    def test_state(self):
        _, _, net, _ = t.r.init(41409999)
        x = torch.arange(32, dtype=t.r.D).view(1, 4, 8) / 7
        s = t.common(net, x, 3)
        y, back = t.step(net, x[:, 3], s, True)
        self.assertIs(back, s)
        torch.testing.assert_close(y, net.layer(x, 2)[:, 3], rtol=0, atol=1e-12)
