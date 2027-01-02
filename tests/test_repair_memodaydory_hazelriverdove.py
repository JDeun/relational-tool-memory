import unittest

import rtm_repair_memodaydory_hazelriverdove as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(370366001, 370366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)
        a = z["design"]["witness"]
        self.assertNotEqual(a["basic"], a["observed"])
        self.assertEqual(len(a["selected"]), 8)

    def test_control(self):
        model = own.Verified()
        model.net, model.index = own.init(80), 1
        x = (
            1 + torch.arange(2 * 7 * 14, dtype=torch.float64).reshape(2, 7, 14) % 19
        ) / 20
        w = own.init(60)
        p, h, r, _ = model.predict(x, w)
        out, h2, r2, _ = model.predict(x, w, "lift_fit")
        self.assertTrue(torch.equal(r, r2) and torch.equal(h, h2))
        self.assertTrue(torch.equal(p[:, 0], out[:, 0]))
        self.assertGreater(float((p - out).abs().max()), 1.0e-6)
        self.assertNotEqual(own.digest(x), own.digest(x.roll(1, 1)))
