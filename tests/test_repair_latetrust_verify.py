import unittest

import numpy as np
import rtm_repair_latetrust_verify as v


class Replay(unittest.TestCase):
    def test_integral(self):
        rng = np.random.default_rng(7194)
        bank = rng.integers(-1, 2, (2, 4, 68, 128))
        state = rng.integers(0, 4, (17, 4, 2, 2, 2, 7, 16))
        state[..., :5, :] = state[:1, ..., :5, :]
        args = (
            bank,
            state,
            np.full((2, 5, 5, 17), 1 / 17),
            np.repeat(list(np.ndindex(8, 2, 2)), 4, 0),
            np.ones(2, bool),
        )
        r = v.score.evaluate(*args)
        v.audit(*args, r)
        r["mean"][0, 0, 0, 0, 0] += 1e-5
        with self.assertRaisesRegex(ValueError, "mean"):
            v.audit(*args, r)
