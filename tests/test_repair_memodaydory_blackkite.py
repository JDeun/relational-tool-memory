import unittest

import rtm_repair_memodaydory_blackkite as b
import torch


class Last(unittest.TestCase):
    def test_read(self):
        _, _, net, _ = b.r.init(39109999)
        x = torch.arange(64, dtype=b.r.D).view(2, 4, 8) / 9
        h = b.terminal(net, b.prefix(net, x[:, :3]), x[:, -1])
        torch.testing.assert_close(h, net.layer(x, 0)[:, -1])
