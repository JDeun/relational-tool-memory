import unittest

import rtm_repair_memodaydory_crownfirfinch as r
import torch


class TestLatent(unittest.TestCase):
    def test_phases(self):
        self.assertEqual(len(r.SEEDS), 8)
        x = torch.ones((1, 2, 10, 2), dtype=torch.float64) / 40
        tab = r.step.return_table(x[:, :, r.step.LABEL])
        compact = r.step.compact473(tab)
        rates = x.new_tensor([[0.5, 0.25, 0.1]])
        g = x.new_tensor([0.75])
        d = x.new_tensor([[0.1, -0.5, 0.4, 0.6, 1.0, -0.2, -1.0, 0.3, 0.5, -0.6]])
        for role in ("live", "both"):
            state = r.shift477((x, compact, rates, g), d, role, False)
            full = r.shift477((x, tab, rates, g), d, role, True)
            r.close(r.flat476(state, False), r.flat476(full, True))
            self.assertTrue(torch.equal(x, state[0]))
            r.close(r.project(full[1]), torch.ones_like(full[1][:, :, :10]))
            self.assertGreater((compact - state[1]).abs().max(), 0.05)
            r.close(r.shift477(state, -d, role, False)[1], compact)

    def test_repair(self):
        z = r.study(range(450566001, 450566002))
        self.assertLess(z["stream_error"], 1.0e-10)
        self.assertEqual(z["switch"]["latent_corrected"], z["switch"]["bind_corrected"])
        self.assertEqual(len(z["switch"]["latent_training"]), 6)
