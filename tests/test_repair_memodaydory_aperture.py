import unittest

import rtm_repair_memodaydory_aperture as a
import torch


class ApertureTests(unittest.TestCase):
    def setUp(self):
        self.freq = torch.tensor([[2, 0, 0, 1, 4, 1], [1, 2, 3, 0, 0, 2]], dtype=a.g.DT)
        self.e = torch.tensor([0.72, -1], dtype=a.g.DT)
        self.theta = torch.arange(116, dtype=a.g.DT).cos() * 0.3

    def test_channel(self):
        self.assertEqual(float(a.CHANNEL[0, 0]), (7**3 + 1) / 8**3)
        self.assertEqual(float(a.CHANNEL[0, 1]), 2 * (1 / 8) * (7 / 8))
        self.assertEqual(float(a.CHANNEL[1, 0]), 7 / 64)
        self.assertEqual(float(a.mass(self.e).sum()), 2.0)

    def test_features(self):
        x, e = a.support(self.freq)
        self.assertTrue(x[6].equal(self.freq[1]))
        self.assertEqual(e[3], 1)
        self.assertEqual(e[9], -1)
        self.assertTrue((a.design(x, e, "linear")[1, 6:] == 0).all())

    def test_exact(self):
        data = a.inputs(a.g.network(701), self.freq, self.e)
        out = a.prediction(data, self.theta, "serial")
        for name in ("exact", "literal"):
            torch.testing.assert_close(
                a.prediction(data, self.theta, name), out, rtol=0, atol=1e-11
            )

    def test_sequential(self):
        data = a.inputs(a.g.network(701), self.freq, self.e)
        result = {
            k: a.prediction(data, self.theta, k, True)
            for k in ("serial", "one", "remove")
        }
        self.assertTrue(result["one"]["state1"].equal(result["serial"]["state1"]))
        self.assertTrue(result["one"]["state1"].equal(result["one"]["state2"]))
        self.assertFalse(result["serial"]["state1"].equal(result["serial"]["state2"]))
        self.assertTrue(result["remove"]["state2"].equal(data[1].previous.state))
