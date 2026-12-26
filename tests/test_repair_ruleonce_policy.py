import unittest

import numpy as np
import rtm_repair_ruleonce_policy as p


class Once(unittest.TestCase):
    def test_gain_bound(self):
        for n in range(16):
            t, g = p.fit(n)
            self.assertGreaterEqual(g.min(), -0.005 - 1e-12)
            self.assertGreaterEqual(g.mean(), -1e-12)
            self.assertIn(t, np.arange(251) / 1000)

    def test_direct(self):
        d = p.trust.inputs()
        d["index"][:, 2] = -1
        d["score"][1:] = np.nan
        rng = np.random.default_rng(7351)
        x = {
            "logits": rng.normal(size=(1, 128, 2, 2)),
            "hidden": rng.normal(size=(128, 2, 5, 4)).astype(np.float32),
        }
        y = p.direct(d, x)
        np.testing.assert_array_equal(y[..., 243], np.sign(d["score"][0]))
        self.assertEqual(y.shape, (4, 128, 245))

    def test_split(self):
        old = p.trust.plans(*p.trust.observations(p.trust.inputs()))
        f = p.restrict(old)
        same = old["category"] != 1
        np.testing.assert_array_equal(
            f["state"][same][..., 4], old["state"][same][..., 1]
        )
