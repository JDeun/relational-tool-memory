import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_whiteridgegull as x


class Conditional(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(
            x.threshold([3.0, 2.0, 1.0], [[1, 1, 1], [-1, 1, 0], [-1, 0, 0]]), 2.0
        )
        self.assertEqual(x.threshold([3.0, 2.0, 1.0], [[0, 0, 0]] * 3), 3.0)

    def test_pairs(self):
        seed = 232956001
        R, _F, M, _law, ask, _ = x.inferred.device(seed, 0)
        obs, *_ = x.shared.observations(seed, R, ask)
        h = x.gates.Features(R, M, obs)
        pool = np.arange(len(h.rhs))[::-1]
        self.assertAlmostEqual(x.pairs(h, pool, True), x.pairs(h, pool, False), 9)
        self.assertAlmostEqual(x.pairs(h, pool, True), x.pairs(h, pool[::-1], True), 9)

    def test_execution(self):
        with patch.object(x, "execute", wraps=x.execute) as f:
            x.collect(232956002, 0, "memory", [[0.0]], None)
            self.assertEqual(f.call_count, 1)

    def test_training(self):
        seed = 232956003
        fit = x.train(seed)
        self.assertEqual(len(fit["quality"]), 16)
        model = x.unpack(fit["params"])
        x.trial(seed, 0, 64, model)
        x.trial(seed + 700, 7, 256, (*model[:-1], [[-1.0e9]]))
