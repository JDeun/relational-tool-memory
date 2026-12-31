import unittest

import rtm_repair_memodaydory_rainvalleydove as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(360566001, 360566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        gen = torch.Generator().manual_seed(7)
        l = torch.rand((2, 2, 9, 2, 2), dtype=torch.float64, generator=gen)
        r = torch.rand((2, 2, 2, 10, 2), dtype=l.dtype, generator=gen)
        d = {
            "left": l / l.sum((2, 3, 4), keepdim=True),
            "right": r / r.sum(3, keepdim=True),
        }
        q = l.new_tensor([0.25, 0.75])
        g = l.new_tensor([[[1.0, -1.0], [0.0, 0.5]], [[-1.0, 0.0], [0.5, 1.0]]])
        result, w = own.conditional(d, q, g)
        other, v = own.conditional(d, q, g, True)
        self.assertTrue(torch.allclose(w, v))
        self.assertTrue(torch.allclose(result["left"], other["left"]))
        self.assertTrue(
            torch.allclose(
                own.join_mass(result, w)[0].sum(1), own.join_mass(d, q)[0].sum(1)
            )
        )
