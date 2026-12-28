import unittest

import numpy as np
import rtm_repair_memodaydory_palepetrel as a


class Laws(unittest.TestCase):
    def test_tiny(self):
        for w in [
            np.array([1.0, 0.0]),
            np.array([0.6, 0.4]),
            np.array([0.5, 0.25, 0.25]),
        ]:
            s = np.outer(w, w)
            for p in [(0, 0, 0), (1, 1, 1), (1, 0, 1)]:
                np.testing.assert_allclose(
                    a.step(s, a.prepare(w), *p), a.dense(s, w, *p), atol=1e-12
                )
        self.assertGreater(a.trial(114399001)["counts"][1], 0)
