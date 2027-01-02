import unittest

import numpy as np
import rtm_repair_gainpair_verify as v


class Agreement(unittest.TestCase):
    def test_panel(self):
        r = np.random.default_rng(7215)
        idx = r.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        f = {
            "bank": r.integers(-1, 2, (2, 4, 68, 128)),
            "choice": r.integers(-1, 2, (2, 118, 128)),
        }
        args = (
            idx,
            f,
            r.integers(-1, 2, (2, 4, 81, 128)),
            r.integers(4, size=v.score.PATH),
            r.integers(4, size=v.score.PATH),
            r.dirichlet(np.ones(17), size=(5, 5)),
            np.ones(2, bool),
        )
        x = v.score.evaluate(*args)
        y = v.check(*args)
        v.compare(x, y)
        x["best"][2, 0, 1] += 0.001
        with self.assertRaises(ValueError):
            v.compare(x, y)
