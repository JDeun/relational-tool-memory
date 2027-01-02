import math
import unittest

import rtm_repair_memodaydory_foamcreeklark as m
import torch


class TestSharing(unittest.TestCase):
    def test_mixture(self):
        p = torch.full((1, 2), 0.5, dtype=torch.float64)
        x = p[:, None, :, None]
        opts = m.options480(
            p, torch.tensor([[math.log(2), -math.log(2)]], dtype=p.dtype), x
        )
        trust = p[:, :1]
        q0, q1 = m.mix480(opts, trust, "live")
        m.close(q0 * (1 - p) + p * q1, torch.ones_like(p))
        m.close(p * q1, p.new_tensor([[7 / 12, 5 / 12]]))
        raw = p.new_tensor([[[1 / 8, 1 / 4], [1 / 4, 1 / 8]]])
        m.close(m.update480(raw, opts, trust, "live"), p.new_tensor([[199 / 380]]))
        m.close(m.update480(raw, opts, trust, "swap"), p.new_tensor([[181 / 380]]))
        m.close(m.update480(raw, opts, trust, "half"), trust)
        m.close(
            m.update480(raw, opts, 0.9 * trust, "recent"), p.new_tensor([[199 / 380]])
        )
        m.close(m.update480(torch.full_like(raw, 0.25), opts, trust, "live"), trust)

    def test_run(self):
        data = m.study(range(456166001, 456166002))
        self.assertEqual(data["switch"]["method"], "sharing")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["sharing_log"][0][0]), 114)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for t in range(at + 2):
                torch.testing.assert_close(
                    torch.tensor(pred["switch"][i][t], dtype=torch.float64),
                    torch.tensor(pred["half_a480"][i][t], dtype=torch.float64),
                    rtol=0.0,
                    atol=1.0e-10,
                )
