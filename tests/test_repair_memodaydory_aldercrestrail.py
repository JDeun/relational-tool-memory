import unittest

import numpy as np
import rtm_repair_memodaydory_aldercrestrail as c


class Transition(unittest.TestCase):
    def test_one_event(self):
        w, job, log = c.draw(166556001, 3, 11)
        self.assertEqual(log.shape, (16, 22))
        self.assertEqual(w.calls, 176)
        self.assertEqual(job.t.x.left.shape, (22,))

    def test_symmetric(self):
        w, _job, log = c.draw(166556002, 2, 10)
        p, _ = c.solve(log, 0.5)
        np.testing.assert_array_equal(c.gate.link(p, w.obs.q), np.full_like(p, 0.55))

    def test_full(self):
        model = c.b.fit(166556003)
        r = c.trial(166556004, 7, c.r.initial(166556005), model, n=12)
        self.assertEqual(r["scores"]["memory"], r["scores"]["direct"])
