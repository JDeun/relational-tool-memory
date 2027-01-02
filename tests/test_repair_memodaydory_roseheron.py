import unittest

import numpy as np
import rtm_repair_memodaydory_roseheron as r


class Sites(unittest.TestCase):
    def test_reverse(self):
        self.assertEqual(r.fit(np.array([[1, 1, -1, -1]])), (0.0625, 0.0625, 1.0))

    def test_dynamic(self):
        for i, w in enumerate(r.LAWS[:2]):
            self.assertAlmostEqual(
                r.evaluate(w, w)[0], float(r.t.plan(r.t.start(i), 6)[0])
            )
