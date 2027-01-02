import unittest

import rtm_repair_memodaydory_ravencliffauk as m
import torch


class TestSpread(unittest.TestCase):
    def test_scale(self):
        x = torch.tensor([[[[0.25, 0.75]]]], dtype=torch.float64)
        u = x.new_tensor([[[[-0.2, 0.6]]]])
        for role, values in [
            ("live", [-4.4, 2.0]),
            ("against", [5.2, -1.2]),
            ("offset", [-4.8, 1.6]),
            ("common", [0.4, 0.4]),
            ("plain", [-0.2, 0.6]),
        ]:
            torch.testing.assert_close(
                m.scale482(x, u, role), x.new_tensor(values).reshape_as(u).tanh()
            )
        common = torch.full_like(x, 0.4)
        torch.testing.assert_close(m.scale482(x, common, "live"), common.tanh())

    def test_run(self):
        data = m.study(range(460166001, 460166002))
        self.assertEqual(data["switch"]["method"], "spread")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["spread_log"][0][0]), 148)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name, expected in (
                ("skipfirst", "conditional473"),
                ("pulse", "switch"),
            ):
                p = pred[name + "_a482"][i][at + 1]
                q = pred[expected][i][at + 1]
                self.assertLess(
                    max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                )
