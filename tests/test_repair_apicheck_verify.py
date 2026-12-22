import unittest

import numpy as np
import rtm_repair_apicheck_verify as v


class Independent(unittest.TestCase):
    def test_all(self):
        rng = np.random.default_rng(7431)
        y = rng.integers(0, 3, (2, 2, 16, 32, 5)) * 0.5
        lang = rng.permutation(np.arange(512) % 2).reshape(16, 32)
        rates = np.array([0.4, 0.8])
        v.compare(
            v.reconstruct(y, lang, rates), {"scores": y, **v.s.scoring(y, lang, rates)}
        )
