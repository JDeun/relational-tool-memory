"""Check the standalone coefficient bundle without fitting trial inputs."""

import unittest

import rtm_repair_memodaydory_deckfit as f
import torch


class Deckfit(unittest.TestCase):
    def test_shapes_and_bound(self):
        cfg, w, _ = f.cw.fixture(197)
        net = f.cw.Dory(cfg, w, f.cw.recurrent)
        p = f.sp.prior()
        coeffs = {"internal": p, "mlpDirect": p + 1}
        alpha = (None, torch.tensor([0.0, 0.5, 1.0, 0.0], dtype=p.dtype))
        table = torch.ones(2, 4, 4, dtype=p.dtype) / 16
        result = f.export(net, p, table, coeffs, dict.fromkeys(coeffs, alpha))
        self.assertEqual(result["bound"], 0)
        self.assertEqual(len(result["internal"]), 49)
        self.assertEqual(result["internalAlpha"][2], 1.0)
        self.assertNotIn("labels", result)

    def test_finite(self):
        cfg, w, _ = f.cw.fixture(198)
        net = f.cw.Dory(cfg, w, f.cw.recurrent)
        p = f.sp.prior()
        bad = p.clone()
        bad[0] = float("nan")
        coeffs = {"internal": p, "mlpDirect": p}
        with self.assertRaises(ArithmeticError):
            f.export(net, bad, p, coeffs, dict.fromkeys(coeffs, (None, p)))
