import math
import unittest

import rtm_repair_memodaydory_wildecoveauk as m
import torch


class TestSeparate(unittest.TestCase):
    def test_cancel(self):
        p = torch.full((1, 2), 0.5, dtype=torch.float64)
        opts = m.prev.options480(
            p, p.new_tensor([[math.log(2), -math.log(2)]]), p[:, None, :, None]
        )
        raw = p.new_tensor([[[1 / 8, 1 / 4], [1 / 8, 1 / 4]]])
        for role, want in (
            ("live", [41 / 80, 39 / 80]),
            ("rotate", [39 / 80, 41 / 80]),
            ("swap", [39 / 80, 41 / 80]),
            ("pool", [0.5, 0.5]),
            ("half", [0.5, 0.5]),
        ):
            m.prev.close(m.update_b480(raw, opts, p, role), p.new_tensor([want]))
        m.prev.close(
            m.marginals480(p.new_tensor([[0, 0.2]]), p.new_tensor([[0, 0.6]]), p),
            p.new_tensor([[0.5, 0.75]]),
        )

    def test_run(self):
        data = m.study(range(456366001, 456366002))
        self.assertEqual(data["switch"]["method"], "separate")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["separate_log"][0][0]), 123)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for t in range(at + 2):
                torch.testing.assert_close(
                    torch.tensor(pred["switch"][i][t], dtype=torch.float64),
                    torch.tensor(pred["half_b480"][i][t], dtype=torch.float64),
                    rtol=0.0,
                    atol=1.0e-10,
                )
