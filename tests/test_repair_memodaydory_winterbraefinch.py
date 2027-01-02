import unittest

import rtm_repair_memodaydory_winterbraefinch as m
import torch


class TestTransport(unittest.TestCase):
    def test_transport(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        x[0, 0, :2, 0] = x.new_tensor([0.45, 0.55])
        u = x.new_tensor([[2 / 3, 1 / 3] + [0.0] * 8])
        tag = m.contrast481(u, u.new_tensor([[1 / 3, 2 / 3] + [0.0] * 8]))
        m.close(tag, u.new_tensor([[1 / 3, -1 / 3] + [0.0] * 8]))
        flow = u.new_zeros((1, 10, 4))
        flow[0, :2, 0] = x[0, 0, :2, 0]
        carried = m.carry481(tag, flow, x, None, None, None, None, False)
        m.close(carried, tag)
        dev = carried - (m.wires481(x) * carried).sum(1, keepdim=True)
        m.close(
            m.wires481(x) * (1 + 0.4 * dev),
            u.new_tensor([[129 / 250, 121 / 250] + [0.0] * 8]),
        )
        flow[0, 1, 0] = 0
        flow[0, 1, 1] = 0.55
        x[0, 0, :2, 0] = x.new_tensor([1.0, 0.0])
        m.close(
            m.carry481(tag, flow, x, None, None, None, None, False),
            u.new_tensor([[-1 / 30] + [0.0] * 9]),
        )

    def test_run(self):
        data = m.study(range(458166001, 458166002))
        self.assertEqual(data["switch"]["method"], "provenance")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["provenance_log"][0][0]), 78)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name, expected in (
                ("skipfirst", "conditional473"),
                ("pulse", "switch"),
            ):
                p = pred[name + "_a481"][i][at + 1]
                q = pred[expected][i][at + 1]
                self.assertLess(
                    max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                )
