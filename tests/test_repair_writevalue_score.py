import unittest

import numpy as np
import rtm_repair_writevalue_score as s
from rtm_repair_writevalue_counts import recount


def fixture():
    rng = np.random.default_rng(7235)
    index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, 0))
    bank = rng.integers(-1, 2, (2, 4, 68, 128), dtype=np.int8)
    grid = rng.integers(-1, 2, (2, 4, 81, 128), dtype=np.int8)
    grid[:, :, 0] = bank[:, :, 13]
    state = rng.integers(0, 4, s.dev.use.PATH, dtype=np.int8)
    mode = rng.integers(0, 3, (4, 2, *state.shape[:-1], 128), dtype=np.int8)
    mass = rng.dirichlet(np.ones(17), size=(5, 5))
    return index, bank, grid, state, mode, mass


class Accuracy(unittest.TestCase):
    def test_equivalent_to_ticket_replay(self):
        args = fixture()
        for a, b in zip(s.integrate(*args), recount(*args), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)

    def test_always_fused(self):
        index, bank, grid, state, mode, mass = fixture()
        mode.fill(2)
        p = {"clean": np.full((3, 2, 128), 2), "mode": mode}
        result = s.evaluate(index, bank, grid, state, mass, p, np.ones(2, bool))
        np.testing.assert_allclose(result["delta"][..., 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(result["cleanLoss"], 0.0)
        self.assertFalse(result["gate"].any())
        self.assertFalse(result["both"].any())
