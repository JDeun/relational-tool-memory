import unittest

import numpy as np
import rtm_repair_memodaydory_hazelpipit as p


class Window(unittest.TestCase):
    def test_all(self):
        rng = np.random.default_rng(77394022)
        for i, key in enumerate(p.MODES):
            row = p.audit(rng, key, 16)
            self.assertEqual(row[1], [0, 0, 64, 64, 0, 16, 0, 16, 64, 0][i])
            self.assertEqual(row[-1], 16 * 29)

    def test_unseen(self):
        w = p.draw(np.random.default_rng(77394023), 24, "split")
        x = p.prefix(w)
        other = w.sensor.copy()
        other[:, 7:] *= -1
        self.assertTrue(np.array_equal(x, p.prefix(w._replace(sensor=other))))
