import unittest

import numpy as np
import rtm_repair_memodaydory_jadeprion as q


class Revision(unittest.TestCase):
    def test_same(self):
        rng = np.random.default_rng(82199001)
        net = q.d.train(rng)
        dev = q.c.draw(rng, 12)
        dev = dev._replace(change=np.ones(12))
        x = q.assess(dev, net, [q.e.kernel(net, m) for m in ("all", "independent")])
        for k in ("repair", "rate", "task"):
            self.assertEqual(x["scores"][k], x["scores"]["stale"])
