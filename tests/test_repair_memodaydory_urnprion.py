import unittest

import numpy as np
import rtm_repair_memodaydory_urnprion as u


class Update(unittest.TestCase):
    def test_repair(self):
        rng = np.random.default_rng(78394011)
        w = u.d.draw(rng, 32, "split")
        for t in ("before", "after", "last"):
            v = u.check(rng, w, u.d.a.params(), t)
            self.assertEqual(v["exact"], [1] * 3)
            self.assertEqual(v["other"][0], v["own"][0] * 3)

    def test_immutable(self):
        rng = np.random.default_rng(78394012)
        w = u.d.draw(rng, 32, "brief")
        xs, ys, ids, _, _ = u.edits(rng, w, u.d.a.params(), "before")
        self.assertTrue(np.array_equal(*ys))
        self.assertTrue(np.array_equal(u.d.history(w, ids)[:, :7], xs[1]))
