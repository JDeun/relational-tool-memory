import unittest

import numpy as np
import rtm_repair_memodaydory_dawnmeadowrobin as d
import torch


class Matched(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.seed = 249766001
        self.counts = d.a.train(self.seed)

    def test_both(self):
        f = d.r.Filter(*d.c.sharpen(self.counts[1]))
        for t in range(25):
            z = d.components(f)
            np.testing.assert_array_equal(z, d.components(f, True))
            self.assertAlmostEqual(
                z[1].sum() / z[:2].sum(), min(13, max(0, t - 5)) / 26
            )
            f.observe(((1, t % 2), (4, t // 3 % 2)))

    def test_mixed(self):
        data = d.samples(self.seed, self.counts)
        p = d.c.init(self.seed)
        nets = [d.fit(data, p, carry)[0] for carry in (True, False)]
        for k in (1, 7):
            row = d.validate(self.seed, k, self.counts, *nets)
            self.assertEqual(row["scores"]["memory"], row["scores"]["direct"])
            self.assertTrue(all(score[3] == 0 for score in row["scores"].values()))
            self.assertEqual(row["diag"]["revision"], 3)
