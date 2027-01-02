import base64
import unittest

import numpy as np
from rtm_change_memory import Cells, start
from rtm_change_trial import MODES, forced, play
from rtm_change_world import Query


class TrialTests(unittest.TestCase):
    def setUp(self):
        start(201)
        self.models = [Cells(), Cells()]

    def test_horizon(self):
        x = np.arange(10 * 4 * 3).reshape((10, 4, 3)) % 2
        for mode in MODES:
            query = Query(x)
            trace = play(self.models, mode, 4, 10, query)
            self.assertEqual(query.used, 10)
            v = np.frombuffer(base64.b64decode(trace), dtype=np.uint8).reshape(10, 4)
            np.testing.assert_array_equal(
                v % 2, np.take_along_axis(x, (v // 2)[:, :, None], 2)[:, :, 0]
            )

    def test_partial_intervention(self):
        history = np.zeros((7, 4, 2), dtype=np.int64)
        history[::2, :, 1] = 1
        d = forced(self.models, history)
        joint, skip = [d["responses"][k] for k in ("joint", "skip_new")]
        self.assertEqual(joint[0], skip[0])
        self.assertNotEqual(joint[1], skip[1])
        self.assertEqual(d["repair"][0][3], joint[1])
        self.assertEqual(d["repair"][1][1], joint[1])
