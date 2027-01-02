import unittest

import numpy as np
import rtm_repair_memodaydory_mistcliffrail as c


class Policy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, cls.stats = c.train(168556001)

    def test_slope(self):
        pre, post, err = self.stats
        self.assertGreater(pre, post)
        self.assertLess(err, 1e-6)

    def test_update(self):
        job = c.a.Task(168556002, 3, 40)
        w = job.observe()
        act = np.arange(80) % 4
        y = job.ask(act)
        np.testing.assert_allclose(
            c.update(w.z, act, y), c.a.posterior(w.z, act, y), atol=2e-12
        )

    def test_split(self):
        for k in range(8):
            c.trial(168556100 + k, k, self.net, 40)
