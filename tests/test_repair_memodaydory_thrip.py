import unittest

import rtm_repair_memodaydory_thrip as p
import torch


class Scaling(unittest.TestCase):
    def test_first(self):
        b = torch.tensor([[0.5, 0.5]], dtype=p.a.DT)
        ref = p.a.reference(b)
        z = p.scale(b, ref)
        self.assertAlmostEqual(z[0, 1].item(), p.a.DECAY / 1.5)
        self.assertGreater(z[0, 2].item(), (p.a.DECAY / 1.5) ** 2)

    def test_raw(self):
        b = torch.tensor([[-0.5, 0.5, -0.25, 0.0]], dtype=p.a.DT)
        x = p.a.read(p.a.d.recurrent, p.a.parameters(b))
        ref = p.a.reference(b)
        torch.testing.assert_close(
            x, ref * p.scale(b, ref)[..., None, None], atol=1e-11, rtol=0
        )

    def test_mask(self):
        b = torch.zeros(1, 3, dtype=p.a.DT)
        ref = p.a.reference(b)
        x = ref.clone()
        x[:, 2] = -x[:, 2]
        row = p.report(x, ref, ref, 3)
        self.assertEqual(row["first_error"], 2)
        self.assertEqual(row["invalid"], 1)
