import unittest

import rtm_repair_memodaydory_prairiewindauk as m
import torch


class TestCells(unittest.TestCase):
    def test_replay(self):
        z = m.study(range(438566001, 438566002))
        self.assertEqual(z["switch"]["method"], "cells")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, (t, *_) in enumerate(z["checks"]):
            for k, end in (
                ("switch_check", 20),
                ("flat_b471", t + 2),
                ("reverse_cell471", t + 2),
                ("repair_switch", 0 if z["damage"][i] else 20),
            ):
                torch.testing.assert_close(
                    torch.tensor(p["switch"][i][:end], dtype=torch.float64),
                    torch.tensor(p[k][i][:end], dtype=torch.float64),
                    atol=1.0e-10,
                    rtol=0.0,
                )
            if i // 2 % 2:
                m.close(
                    torch.tensor(p["flat_b471"][i], dtype=torch.float64),
                    torch.tensor(p["switch"][i], dtype=torch.float64),
                )

    def test_center(self):
        g = torch.Generator().manual_seed(471678)
        v = torch.rand((2, 9, 2, 28, 2), dtype=torch.float64, generator=g)
        v[:, :, :, 0] = 0.0
        v /= v.flatten(1).sum(1)[:, None, None, None, None]
        first = m.cause_join471(v, "local", False)
        m.close(first, m.cause_join471(v, "local", True))
        reverse = m.cause_join471(v, "reverse", False)
        flat = m.cause_join471(v, "flat", False)
        self.assertGreater(float((first - flat).abs().max()), 1.0e-6)
        m.close(0.5 * (first + reverse), flat)
        m.close(first.sum(1), flat.sum(1))
        m.close(first[:, 0], flat[:, 0])
