import unittest

import torch
from rtm_csv_circle import World
from rtm_csv_net import Memory, design, weights
from rtm_csv_trial import choose, execute


class TestTrial(unittest.TestCase):
    @torch.no_grad()
    def test_log(self):
        torch.manual_seed(14)
        model = Memory()
        raw = choose(
            next(design()), model, Memory(), weights(model), Memory(coupled=False)
        )
        self.assertEqual(raw["plans"]["memory"], raw["plans"]["reapplied"])
        self.assertEqual(raw["plans"]["exchanged"], raw["plans"]["withdrawn"])
        for k in ["memory", "lookup0", "exchanged"]:
            p = raw["plans"][k]
            calls, y, values = execute(World((2, 0, 3, 1, 0), (1, 1, 1, 1)), p)
            self.assertEqual(len(p["probes"]), len(calls))
            self.assertEqual(len(values), 2)
            self.assertEqual(len(y), 2)
