import unittest

import numpy as np
import rtm_repair_memodaydory_whitesander as w
import torch


class Restore(unittest.TestCase):
    def test_conflict(self):
        with self.assertRaises(ValueError):
            w.evidence([((0, 0, 1), 1), ((0, 0, 1), 0)], {})
        with self.assertRaises(ValueError):
            w.evidence([], {(0, 0, 1): 1})

    def test_replay(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(944)
        data, scale = w.r.dataset(rng, 8)
        bundle, _ = w.r.setup(873, rng, data, 2)
        counts = w.one(rng, bundle, scale, 1)
        self.assertEqual(counts["early"][0], 8)
