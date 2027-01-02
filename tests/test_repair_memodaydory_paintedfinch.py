import unittest

import rtm_repair_memodaydory_paintedfinch as p
import torch


class Laws(unittest.TestCase):
    def test_models(self):
        d = p.r.ROWS.repeat_interleave(16, 0)
        y = p.r.ROWS.repeat(16, 1)
        self.assertEqual(len(list(p.candidates(d, y))), 23)
        self.assertEqual(p.fit(d, y)[0], "none")

    def test_double(self):
        for edge in p.PAIRS:
            kernel = p.actual(edge, "double")
            self.assertTrue(torch.equal(kernel.sum(1), torch.ones(16, dtype=p.D)))
