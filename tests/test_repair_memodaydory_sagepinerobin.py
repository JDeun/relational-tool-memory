import math
import unittest

import rtm_repair_memodaydory_sagepinerobin as m
import torch


class TestOpposed(unittest.TestCase):
    def test_sign(self):
        p = torch.full((1, 2), 0.25, dtype=torch.float64)
        x = torch.full((1, 1, 2, 1), 0.5, dtype=p.dtype)
        d = torch.full_like(p, math.log(2))
        opts = m.opposite480(p, d, x)
        a = torch.full((1, 1), 0.5, dtype=p.dtype)
        q0, q1 = m.root.mix480(opts, a, "live")
        m.root.close((1 - p) * q0 + p * q1, torch.ones_like(p))
        m.root.close(p * q1, torch.full_like(p, 19 / 70))
        m.root.close(p * opts[0][1], torch.full_like(p, 1 / 7))
        m.root.close(p * opts[1][1], torch.full_like(p, 2 / 5))
        m.root.close(m.neutral480(p, d, x)[0][1], torch.ones_like(p))
        raw = p.new_tensor([[[3 / 16, 1 / 8], [3 / 16, 1 / 8]]])
        m.root.close(
            m.root.update480(raw, opts, a, "live"),
            a.new_tensor([[0.05 + 0.9 * 49 / 89]]),
        )

    def test_run(self):
        data = m.study(range(456566001, 456566002))
        self.assertEqual(data["switch"]["method"], "opposed")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["opposed_log"][0][0]), 114)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for t in range(at + 2):
                torch.testing.assert_close(
                    torch.tensor(pred["switch"][i][t], dtype=torch.float64),
                    torch.tensor(pred["half_c480"][i][t], dtype=torch.float64),
                    rtol=0.0,
                    atol=1.0e-10,
                )
