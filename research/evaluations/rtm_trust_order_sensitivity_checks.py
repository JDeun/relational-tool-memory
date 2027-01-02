"""Check the two half-gain conditions, paired averaging and order replay."""

import unittest

import numpy as np
import rtm_trust_order_sensitivity as sensitivity


class OrderSensitivity(unittest.TestCase):
    def test_margin(self):
        a = np.ones(16)
        for k, x in (("block", a), ("random", -a)):
            v = sensitivity.summarize(x, x / 2, k)
            self.assertTrue(v["stable"] and v["overall"])
            self.assertEqual(v["passedSeeds"], 16)
        self.assertFalse(sensitivity.summarize(a, a, "random")["overall"])
        self.assertFalse(sensitivity.summarize(-a, a, "block")["overall"])

    def test_single_seed(self):
        a = np.ones(16)
        g = 0.49 * a
        g[0] = 1
        v = sensitivity.summarize(a, g, "block")
        self.assertTrue(v["overall"])
        self.assertFalse(v["stable"])
        self.assertFalse(v["leaveOneOut"][0])
        self.assertEqual(v["passedSeeds"], 1)

    def test_pairs(self):
        shape = (4, 32, 64)
        raw = np.zeros(shape)
        v = np.arange(32) / 32
        mask = np.tile(np.arange(32) % 2 == 0, (4, 1))
        g = sensitivity.pairs(raw, np.ones(shape), raw, mask, v[:, None, None, None])
        np.testing.assert_allclose(g, (v**2).reshape(16, 2).mean(1))

    def test_direct_replay(self):
        module = sensitivity.schedule
        data = module.b.fresh.read(module.DIRECT)
        r = data["policies"]
        q = np.array(r["reset"]["avg"]).reshape(256, 64)
        prior = {"partial": {"weights": r["partial"]["avg"]}}
        for name, orders in (("random", module.shuffled()), ("block", module.blocks())):
            np.testing.assert_array_equal(orders, data["orders"][name])
            sensitivity.sequence(q, name, orders, prior, r)
