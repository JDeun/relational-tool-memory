import unittest

import numpy as np
import rtm_repair_memodaydory_cloverbridgetern as c


class Transfer(unittest.TestCase):
    def test_states(self):
        for k in range(8):
            w, j, y, x = c.draw(170556001 + k, k, 26)
            p = c.weights(c.d.channels(w), j, y)
            np.testing.assert_allclose(p, c.expand(w, j, y, c.d.COEF), atol=2e-12)
            self.assertEqual(x.size, c.SIZES[k // 2])

    def test_once(self):
        job = c.Multi(170556101, 3, 32)
        job.observe()
        job.ask(c.h.choose(job.seed, job.n))
        job.reveal()
        with self.assertRaises(AssertionError):
            job.ask(np.zeros(job.n, int))

    def test_answers(self):
        model = c.fit(170556201)
        for k in range(8):
            c.trial(170556301 + k, k, model, 40)
