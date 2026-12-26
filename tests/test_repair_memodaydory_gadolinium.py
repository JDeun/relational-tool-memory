import unittest

import rtm_repair_memodaydory_gadolinium as gd
import torch


class Gadolinium(unittest.TestCase):
    def test_ignore(self):
        x = torch.tensor([[0.6, 0, 0, 0, 0, 0, -0.75]], dtype=gd.DT)
        torch.testing.assert_close(gd.posterior(x), x[:, [0, 1, 2, 6]])

    def test_known(self):
        x = torch.tensor([[0.6, 0.5625, 0.5625, 0.6, 0.6, 1, 0.75]], dtype=gd.DT)
        z = gd.posterior(x)[0]
        self.assertAlmostEqual(float(z[0]), (0.6 + 0.75 * 0.5625) / 1.45)
        self.assertAlmostEqual(float(z[2]), 1.35 / 1.45)
        self.assertEqual(float(z[3]), 0.75)

    def test_measures(self):
        y = torch.ones(2, 4, dtype=gd.DT)
        z = y.clone()
        z[1, 2] = -1
        d = gd.measures(z, y, torch.ones_like(y, dtype=torch.bool))
        self.assertEqual(
            (d["joint"], d["lost"], d["invalid"], d["loo_min_delta"]), (1, 1, 1, -1)
        )

    def test_forecast(self):
        f = gd.ta.encode(1734599)
        w = {k: gd.ta.initialize(1734599, k) for k in gd.ta.DIMS}
        obs, _, _ = gd.ta.br.generate(1734599, 3, 3, 3)
        p = gd.forecast(f, w, obs, 3, 3)
        torch.testing.assert_close(p["site4"], p["site4_exact"], rtol=0, atol=1e-10)
        self.assertTrue(all(v.shape == (3, 4) for v in p.values()))
