import unittest

import rtm_repair_memodaydory_silverpondwren as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(370566001, 370566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        model = own.Centered()
        model.net, model.index = own.blocks.init(80), 0
        x = (
            1 + torch.arange(3 * 8 * 14, dtype=torch.float64).reshape(3, 8, 14) % 19
        ) / 20
        x[..., :8] = torch.cat(
            [u / u.sum(-1, keepdim=True) for u in x[..., :8].chunk(2, -1)], -1
        )
        w = own.blocks.init(60)
        p, _h, r, _ = model.predict(x, w)
        held, replay, off = model.isolate(x, r, w)
        torch.testing.assert_close(off, own.mix(x, x[..., 10]), atol=1.0e-12, rtol=0.0)
        self.assertGreater(float((held - replay).abs().max()), 1.0e-7)
        # Equivalent expressions differ in rounding, but never in selected class.
        self.assertLess(own.agree(held[:, 0], replay[:, 0]), 1.0e-15)
        torch.testing.assert_close(
            p[:, 0], model.predict(x, w, "disabled")[0][:, 0], atol=1.0e-12, rtol=0.0
        )
