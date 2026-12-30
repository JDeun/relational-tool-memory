import unittest

import numpy as np
import rtm_repair_memodaydory_rainwillowtern as d


class Exact(unittest.TestCase):
    def test_prefix(self):
        seq = []
        for n in range(24):
            seq.append(
                (np.array([0.21, 0.79]) if n % 3 else np.array([0.6, 0.4]), n % 2)
            )
            np.testing.assert_allclose(
                d.replay(seq), d.external(seq), atol=1e-12, rtol=0
            )

    def test_transitions(self):
        seed = 252166001
        counts = d.m.train(seed, d.z.Clock)
        for k in (0, 2, 5, 7):
            row = d.validate(seed, k, counts)
            self.assertEqual(row["scores"]["memory"], row["scores"]["direct"])
            self.assertEqual(row["diag"]["revision"], 3)
