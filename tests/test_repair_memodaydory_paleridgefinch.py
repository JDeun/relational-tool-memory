import unittest

import numpy as np
import rtm_repair_memodaydory_paleridgefinch as e


class TestGain(unittest.TestCase):
    def test_channel(self):
        same = np.array([[0.35, 0.15], [0.35, 0.15]])
        self.assertAlmostEqual(e.gain(same, e.PROXY), 0.0)
        linked = np.eye(2) * 0.5
        self.assertAlmostEqual(e.gain(linked, e.PROXY), 0.09)
        for small in (True, False):
            state = e.c.start() if small else e.u.start()
            np.testing.assert_allclose(e.joint(state, small), 0.25, atol=1e-12)

    def test_live(self):
        seed = 256966001
        params = e.d.fit(seed)
        row = e.validate(seed, 5, *params)
        self.assertEqual(row["scores"]["valuesame"][3], row["scores"]["value"][3])
        self.assertEqual(row["scores"]["valuecross"][3], row["scores"]["valuefull"][3])
        self.assertTrue(0 <= row["diag"]["infoRD"] <= 1e9)
