import unittest

import numpy as np
import rtm_repair_useagain_verify as v


class UseCheck(unittest.TestCase):
    def test_counts(self):
        rng = np.random.default_rng(7218)
        index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        b = rng.integers(-1, 2, (2, 4, 68, 128))
        x = rng.integers(-1, 2, (2, 4, 81, 128))
        x[:, :, 0] = b[:, :, 13]
        args = (
            index,
            b,
            x,
            rng.integers(4, size=v.p.PATH),
            rng.dirichlet(np.ones(17), size=(5, 5)),
            rng.integers(3, size=v.p.PATH),
            np.ones(2, bool),
        )
        v.compare(v.score.evaluate(*args), v.verify(*args))

    def test_tamper(self):
        q = np.full((4, 16), 0.5)
        state = np.broadcast_to(np.arange(4)[None, :, None, None, None, None], v.p.PATH)
        f = {"confidence": np.full(v.p.PATH, 0.7), "mode": np.ones(v.p.PATH)}
        args = q, np.full(17, 0.5), np.zeros_like(state), state
        v.audit(f, *args)
        f["mode"].flat[0] = 2
        with self.assertRaises(ValueError):
            v.audit(f, *args)
