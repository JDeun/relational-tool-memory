import unittest

import numpy as np
import rtm_repair_memodaydory_mistlark as f


class Dynamic(unittest.TestCase):
    def test_brute(self):
        rng = np.random.default_rng(81999001)
        d = f.c.draw(rng, 1)
        net = f.d.train(rng)
        s = f.d.posterior(net, d.history)
        f.verify(net, s, f.moments(s, f.kernel(net)), d.task, "all")

    def test_counts(self):
        self.assertEqual(len(f.I), 48)
        self.assertTrue((f.I // 2 != f.J // 2).all())
