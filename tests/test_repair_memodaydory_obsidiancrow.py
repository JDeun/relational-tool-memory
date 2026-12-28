import unittest

import numpy as np
import rtm_repair_memodaydory_obsidiancrow as d


class Restore(unittest.TestCase):
    def test_cut(self):
        rng = np.random.default_rng(991386)
        w = d.h.draw(rng, 32, 7)
        p = d.o.a.params()
        for k in ("late", "error"):
            edits = d.edit(rng, w, p, k)
            (old, new), dev, pos, slot = edits
            self.assertLessEqual(len(dev), 16)
            self.assertTrue(np.array_equal(old[:, -1], new[:, -1]))
            self.assertTrue((pos < 7).all())
            if k == "late":
                self.assertTrue((old[dev, pos, slot] == 0).all())
            result = d.audit(
                (p, None, None, None, None), edits, w.task, d.h.query(w), "bayes"
            )
            self.assertEqual(result["exact"], [1] * 3)
