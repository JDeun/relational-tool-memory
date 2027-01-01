import unittest

import rtm_repair_memodaydory_northpinequail as own
import torch


class TestStages(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(434366001, 434366002))
        e = z["stage"]
        self.assertEqual(e["method"], "fold")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, check in enumerate(z["checks"]):
            t = check[0]
            for k, end in (
                ("stage_check", 20),
                ("stage_drop", 2),
                ("phase_a469", 2),
                ("fold_first469", 3),
                ("fold_drop469", 2),
                ("phase112", 1),
                ("always468", 1),
                ("repair_stage", 0 if z["damage"][i] else 20),
            ):
                torch.testing.assert_close(
                    torch.tensor(p["stage"][i][:end], dtype=torch.float64),
                    torch.tensor(p[k][i][:end], dtype=torch.float64),
                    atol=1.0e-10,
                    rtol=0.0,
                )
            for j in range(t + 1):
                q = e["hist"][i][j]
                self.assertAlmostEqual(sum(v[0] for v in q), 1.0, places=10)
                self.assertGreater(min(min(v[1:]) for v in q), 0.0)

    def test_shared_transition(self):
        g = torch.Generator().manual_seed(469085)

        def rand(*s):
            return torch.rand(*s, dtype=torch.float64, generator=g)

        m = rand(4, 28)
        m[0, own.phase.LABEL == 4] = 0.0
        w = own.divide469(m)
        a = rand(4, 3, 2, 10, 2)
        a[0, :, :, 4] = 0.0
        u, v = rand(2, 4)
        full = a[:, :, :, own.phase.LABEL, :] * w[:, None, None, :, None]
        expected = own.read_phase469(own.advance_phase469(full, u, v))
        own.close(expected, own.compact_shift469(a, w, u, v))
