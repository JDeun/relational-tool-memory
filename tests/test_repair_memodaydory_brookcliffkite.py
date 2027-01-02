import unittest

import rtm_repair_memodaydory_brookcliffkite as m
import torch


class TestShared(unittest.TestCase):
    def test_replay(self):
        z = m.study(range(438366001, 438366002))
        self.assertEqual(z["switch"]["method"], "common")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, (t, *_) in enumerate(z["checks"]):
            for k, end in (
                ("switch_check", 20),
                ("flat_b471", t + 2),
                ("evidence471", t + 2),
                ("opposite_b471", t + 2),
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

    def test_linear(self):
        g = torch.Generator().manual_seed(471320)
        v = torch.rand((2, 6, 9, 2, 28, 2), dtype=torch.float64, generator=g)
        on = v / v.flatten(2).sum(2)[:, :, None, None, None, None]
        off = on.sum(2)
        b = m.normalize(torch.rand((2, 6), generator=g, dtype=v.dtype))
        rate = m.allocation471(b.roll(1, 1), b, "evidence")
        main = m.join471(off, on, b, rate)
        reverse = m.join471(off, on, b, 1 - rate)
        flat = m.join471(off, on, b, torch.full_like(rate, 0.5))
        m.close(0.5 * (main + reverse), flat)
        m.close(main.sum(1), flat.sum(1))
        m.close(main[:, 0].flatten(1).sum(1), v.new_full((2,), 0.5))
