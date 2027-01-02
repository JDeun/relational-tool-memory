import unittest

import numpy as np
import rtm_repair_memodaydory_lochsidekite as d


class Average(unittest.TestCase):
    def test_descent(self):
        _, (pre, post, err) = d.r.train(166756001, True)
        self.assertLess(post, pre)
        self.assertLess(err, 1e-6)

    def test_zero(self):
        net = d.r.initial(166756002)
        z = d.a.draw(166756003, 3, 19).obs
        zeros = np.zeros_like(z.old)
        self.assertTrue(np.all(d.fused(z._replace(old=zeros, recent=zeros), net) == 0))

    def test_check(self):
        net = d.r.initial(166756004)
        d.trial(166756005, 4, net, net, d.b.fit(166756006), 12)
