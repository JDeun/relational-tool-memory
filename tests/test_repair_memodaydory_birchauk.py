import unittest

import numpy as np
import rtm_repair_memodaydory_birchauk as a


class Check(unittest.TestCase):
    def test_cross(self):
        rng = np.random.default_rng(120599001)
        net, _ = a.g.train(rng)
        dev, _ = a.layer.data.draw(rng, a.g.links(rng), 6, 0.12)
        event = a.data.pressure(a.g.start(rng, dev), rng)
        w = rng.dirichlet(np.ones(16), len(event.i))
        cell, _, counts, rec = a.check(a.setup(net), net, event, dev, w)
        self.assertEqual(counts[1:3], [0, 0])
        with self.assertRaises(ValueError):
            cell.update(rec)
        with self.assertRaises(ValueError):
            cell.score(dev.task, event)
