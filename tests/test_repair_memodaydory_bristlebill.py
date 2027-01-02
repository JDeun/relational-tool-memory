import unittest

import rtm_repair_memodaydory_bristlebill as h
import torch


class Drift(unittest.TestCase):
    def test_signal(self):
        prior = h.m.probs(h.m.Law())
        x = torch.eye(3, dtype=h.m.D)
        w, r = h.evidence(x[:1], x[:1].repeat(16, 1), prior)
        self.assertAlmostEqual(r, 16 * h.math.log(2))
        self.assertEqual(float(w[0]), 1.0)

    def test_stable(self):
        u = torch.eye(8, dtype=h.m.D)[0]
        law = h.m.Law(strength=1.6)
        p = h.m.Params(u, law)
        d, rec, t, comp = h.g.episode(27991001, 3, u, p, law)
        priors, trace = h.calibrate(d, p)
        self.assertEqual(trace["joint"]["accept"], 0)
        with torch.no_grad():
            z = h.trial(h.e.Exchange(p, "warm"), priors, d, rec, t, comp)
        row = h.summarize([{"trace": trace, **z}])
        self.assertTrue(row["direct"]["joint"]["safe"])
        self.assertFalse(row["warm"]["command"]["better"])
