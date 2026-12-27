import unittest

import rtm_repair_memodaydory_titspinetail as t
import torch


class Delta(unittest.TestCase):
    def test_trace(self):
        w = t.prior(torch.zeros(16, dtype=t.D), torch.zeros((16, 2), dtype=t.D))
        for mode in t.pf.MODES:
            m = t.pf.actual((0, 2), mode)
            steps, table = t.transitions(m, t.pf.r.ROWS)
            trace, score, _ = t.recurrent(w, steps, table)
            self.assertTrue(torch.equal(table[:, -1], m[t.encode(t.GRID)].T))
            self.assertTrue(torch.allclose(steps.prod(1), table[:, -1]))
            self.assertLess(float(score[:, 0].abs().max()), 1e-12)
            self.assertTrue(torch.equal(score[0, :4], score[1, :4]))
            self.assertEqual(trace.shape, (16, 5, 4, 2))
