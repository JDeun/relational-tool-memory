import unittest

import numpy as np
import rtm_repair_writevalue_verify as v
from test_repair_writevalue_score import fixture


class Replay(unittest.TestCase):
    def test_reconstruct_and_detect_changed_ticket(self):
        rng = np.random.default_rng(7236)
        index, bank, grid, state, _mode, mass = fixture()
        C = rng.random(state.shape)
        signals = rng.random((2, 2, 4, 128)) * 2 - 1
        beta = rng.standard_normal((2, 3, 12, 2))
        policy = v.p.decide(index[:, :2], state, C, signals, beta)
        v.validate(policy, index, signals, C, state, beta)
        args = index, bank, grid, state, mass, policy, np.array([True, False])
        v.compare(v.score.evaluate(*args), v.check(*args))
        policy["mode"].flat[7] = (policy["mode"].flat[7] + 1) % 3
        with self.assertRaisesRegex(ValueError, "ticket"):
            v.validate(policy, index, signals, C, state, beta)
