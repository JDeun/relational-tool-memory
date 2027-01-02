import unittest

import rtm_repair_memodaydory_frostgardenlark as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(364566001, 364566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        r = torch.eye(10, dtype=torch.float64).reshape(10, 1, 10, 1)
        p = r.new_full((10, 1, 1, 1), 0.22)
        g = r.new_full(p.shape, 2.5)
        obs = torch.linspace(0.1, 0.8, 10, dtype=r.dtype).reshape(1, 1, 10, 1)
        const = torch.ones_like(obs)
        old = own.repeated.Rule()
        self.assertTrue(
            torch.allclose(
                own.three(r, const, p, g),
                old.packet(r, const, p, g),
                atol=1.0e-14,
                rtol=0.0,
            )
        )
        self.assertTrue(
            torch.allclose(
                own.three(r, obs, p, g * 0),
                old.packet(r, obs, p, g * 0),
                atol=1.0e-14,
                rtol=0.0,
            )
        )
        self.assertTrue(
            torch.allclose(
                own.three(r, obs, p, g, True),
                own.three(r, obs, p, g),
                atol=1.0e-14,
                rtol=0.0,
            )
        )
        self.assertTrue(
            torch.allclose(
                own.three(r, obs, p, g, pooled=True),
                old.packet(r, obs, p, g),
                atol=1.0e-14,
                rtol=0.0,
            )
        )
        self.assertGreater(
            (own.three(r, obs, p, g) - old.packet(r, obs, p, g)).abs().max().item(),
            1.0e-6,
        )
