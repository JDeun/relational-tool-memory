import unittest

import numpy as np
import rtm_repair_memodaydory_cherryowl as t
import torch


class Optimize(unittest.TestCase):
    def test_data(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(837)
        batch = [t.m.history(rng, law, 8) for law in t.m.LAWS]
        data = t.prep(batch)
        self.assertEqual(data[0].shape, (8, 12))
        net = t.b.init(654)[0]
        x = t.context(net)
        init = [torch.zeros(s, dtype=x.dtype) for s in [(12, 8), (8, 6), (12, 6)]]
        models = {
            mode: t.learn(net, x, mode, data, [torch.arange(8)], init)
            for mode in t.MODES
        }
        out = t.measure(net, x, models, batch)
        self.assertEqual(len(out), 7)
        self.assertAlmostEqual(
            out["direct"][3], np.mean([t.m.compare(s, y)[3, 3] for s, y in batch])
        )
