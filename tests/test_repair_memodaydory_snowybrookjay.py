import unittest

import rtm_repair_memodaydory_snowybrookjay as r
import torch


class Forecast(unittest.TestCase):
    def test_read(self):
        x = torch.zeros(1, 2, 10, 2)
        x[0, 1, 0, 0] = 1
        tab = torch.eye(20)[:, :4]
        self.assertEqual(
            r.answers(x, torch.ones(10, dtype=torch.bool), tab).tolist(),
            [[0.0, 1.0, 0.0, 0.0]],
        )

    def test_live(self):
        seed = 298966001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, _stats = r.learn(seed + 60000, coef, 1)
        v = r.run(seed, 3, "return", True, coef, r.damage(seed, 3, 3), models)
        self.assertEqual(tuple(v["scores"])[:2], ("memory", "direct"))
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
