import unittest

import numpy as np
import rtm_repair_memodaydory_clearpeakchat as j


class Name(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = j.c.fit(178156001)

    def test_public(self):
        job = j.v.g.job(178156002, 2, 64)
        w = job.observe()
        x = job._episode
        s = j.values(
            w,
            np.zeros(job.n),
            (x.inv, x.log, job.size),
            self.model[1],
            self.model[0],
            "memory",
        )
        np.testing.assert_allclose(s, 1.0)

    def test_hidden(self):
        job = j.v.g.job(178156003, 0, 32)
        job.observe()
        x = job._episode
        p = j.source((x.inv, x.log, job.size), self.model[1][1])
        self.assertTrue(np.all((np.array(p) >= 0) & (np.array(p) <= 1)))

    def test_modes(self):
        for k in range(8):
            j.trial(178156101 + k, k, self.model, 48)
