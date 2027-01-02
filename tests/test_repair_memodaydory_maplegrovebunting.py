import unittest

import rtm_repair_memodaydory_maplegrovebunting as m
import torch


class Factorial(unittest.TestCase):
    def test_replay(self):
        z = m.study(range(448366001, 448366002))
        self.assertLess(z["stream_error"], 1.0e-10)
        s = z["switch"]
        self.assertEqual(s["quad_events"], s["fork_events"])
        self.assertEqual(s["quad_corrected"], s["fork_corrected"])
        self.assertEqual(len(s["quad_restored"]), 20)

    def test_effects(self):
        z = torch.tensor(
            [[0.60, 0.20, 0.30, 0.10], [0.4, 0.2, 0.2, 0.4]], dtype=torch.float64
        )
        f = m.features_b476(None, z, None, "live")
        self.assertAlmostEqual(f[0, 2].item(), 0.0)
        self.assertAlmostEqual(f[1, 0].item(), 0.0)
        self.assertAlmostEqual(f[1, 1].item(), 0.0)
        self.assertGreater(f[1, 2].item(), 0.0)
        m.prev.close(f, m.features_b476(None, 2 * z, None, "live"))
        m.prev.close(f[:, 2], -m.features_b476(None, z, None, "minus")[:, 2])
        p = m.independent476(z[:, :3])
        m.prev.close(p[:, 0] * p[:, 3], p[:, 1] * p[:, 2])
        m.prev.close(p.sum(1), torch.ones_like(p[:, 0]))
        m.prev.close(p[0], z[0] / z[0].sum())
