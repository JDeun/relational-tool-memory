import unittest

import numpy as np
import rtm_repair_shiftconflict_verify as v
from test_repair_writevalue_score import fixture


class Decisions(unittest.TestCase):
    def test_replay(self):
        idx, bank, grid, state, mode, mass = fixture()
        rng = np.random.default_rng(7263)
        bank = np.concatenate(
            [bank, grid, rng.integers(-1, 2, (2, 4, 246, 128), dtype=np.int8)], axis=2
        )
        part = rng.uniform(-1, 1, (11, 128, 2, 2))
        d = rng.uniform(-1, 1, (11, 128))
        c = rng.random(state.shape)
        actual = v.p.decide(idx[:, :2], state, c, d[7:], part[7:])
        np.testing.assert_array_equal(
            actual, v.mask(idx, state, c, {"part": part, "drop": d})
        )
        trigger = np.stack([actual, ~actual])
        args = idx, bank, state, mass, mode[0], trigger
        static = rng.random((8, 2, 395))
        passed = np.array([True, False])
        computed = v.s.evaluate(*v.s.integrate(*args), static, passed)
        v.compare(computed, v.check(args, static, passed))
        self.assertFalse(computed["accepted"][1].any())
