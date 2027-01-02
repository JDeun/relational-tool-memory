import unittest

import numpy as np
from rtm_repair_memodayreadoutcome_policy import routes
from rtm_repair_memodayreadoutcome_score import totals


class Hybrid(unittest.TestCase):
    def test_visited_split(self):
        shape = (3, 2, 2, 4, 5)
        old = np.ones((3, 32), np.int8)
        sites = np.broadcast_to(np.arange(8), (*shape, 8)).copy()
        bank = {
            "old": old,
            "site": sites,
            "reply": np.ones_like(sites),
            "prob": np.full((*shape, 32), 0.45),
        }
        ticks = routes(bank)
        scores = np.broadcast_to(np.arange(-4, 5)[:, None, None], (2, 5, 9, 16, 16))
        ctx, restored = totals(scores, np.ones((16, 16, 2)), np.ones((3, 2, 32)), ticks)
        self.assertTrue(restored)
        np.testing.assert_array_equal(
            ctx[0, 0, 0, :, 0].sum(-1), [512, 0, 512, 512, 512, 384, 128]
        )
        sites[..., 0, 0] = 1
        with self.assertRaises(ValueError):
            routes(bank)
