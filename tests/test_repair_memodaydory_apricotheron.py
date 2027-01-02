import unittest

import numpy as np
import rtm_repair_memodaydory_apricotheron as p


class Recheck(unittest.TestCase):
    def test_cut(self):
        w = p.h.draw(np.random.default_rng(991382), 32, 9)
        param = p.o.a.params()
        ch = p.proposal(w, param)
        self.assertTrue(
            np.array_equal(
                ch,
                p.proposal(
                    w._replace(
                        sensor=-w.sensor
                        * np.where(np.arange(9)[None, :, None] < 7, -1, 1)
                    ),
                    param,
                ),
            )
        )
        before, after = p.history(w, ch)
        self.assertTrue(np.array_equal(before[:, :7], after[:, :7]))
        self.assertTrue((np.isin(p.actions(ch)[:, -1], [1, 2]).sum(1) == 1).all())

    def test_no_arrival(self):
        w = p.h.draw(np.random.default_rng(991383), 24, 4)
        self.assertTrue(np.array_equal(*p.history(w, np.arange(24) % 8)))
