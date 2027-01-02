import unittest

import numpy as np
import rtm_repair_memodaydory_aspenglenrail as h


class Families(unittest.TestCase):
    def test_count(self):
        counts = h.train(266966001)
        self.assertEqual(counts.shape, (2, 64))
        self.assertEqual(int((counts - 1).sum()), 256)
        for row in counts:
            self.assertGreater(h.z.law(row).sum(), 0)

    def test_patterns(self):
        rng = np.random.default_rng(266966001)
        links = rng.permutation(6)
        sizes = set()
        for _ in range(256):
            x, y = h.draw(rng, 1, links)
            change = (x ^ y)[links].reshape(2, 3)
            sizes.add(int(change.sum()))
            if change.sum() != 1:
                self.assertTrue((change.min(1) == change.max(1)).all())
        self.assertEqual(sizes, {0, 1, 3, 6})
