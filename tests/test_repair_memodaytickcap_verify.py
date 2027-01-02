import unittest

import numpy as np
from rtm_repair_memodaytickcap_score import count
from rtm_repair_memodaytickcap_verify import enumerate_gaps


class TickLimit(unittest.TestCase):
    def test_enumeration(self):
        rng = np.random.default_rng(9603)
        data = (
            rng.normal(size=(2, 26, 3, 16, 16)),
            4 * rng.integers(3, size=(10, 2, 2, 32)),
            rng.choice([-1, 1], size=(10, 2, 32)),
            rng.integers(2, size=(16, 16, 2)),
        )
        expected = count(*data)
        net, oracle = enumerate_gaps(*data)
        np.testing.assert_array_equal(net, expected["net"])
        np.testing.assert_array_equal(oracle, expected["oracleWins"])
