import unittest

import rtm_repair_memodaydory_gullbill as g
import torch


class Margin(unittest.TestCase):
    def test_tie(self):
        w = torch.ones(2, 8, dtype=g.D) / 8
        steps = torch.full((2, 4, 8), 0.5, dtype=g.D)
        table = torch.cat((torch.ones(2, 1, 8, dtype=g.D), steps.cumprod(1)), 1)
        for native in (True, False):
            for dtype in g.TYPES.values():
                u = g.assess(w, steps, table, steps, dtype, native)
                self.assertEqual(
                    (u["redo"], u["recheck"], u["miss"], u["violate"]), (10, 5, 0, 0)
                )

    def test_safe(self):
        w = torch.zeros(2, 8, dtype=g.D)
        w[:, 0] = 1.0
        steps = torch.full((2, 4, 8), 0.25, dtype=g.D)
        table = torch.cat((torch.ones(2, 1, 8, dtype=g.D), steps.cumprod(1)), 1)
        self.assertEqual(
            g.assess(w, steps, table, steps, torch.float16, True)["redo"], 0
        )
