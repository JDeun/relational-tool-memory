import unittest

import numpy as np
from rtm_repair_memodaypriorcap_score import count
from rtm_repair_memodaypriorcap_verify import compare


class Enumeration(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(9611)
        a, b = 4 * rng.integers(3, size=(2, 9, 2, 2, 32))
        data = (
            rng.normal(size=(2, 26, 3, 16, 16)),
            a,
            b,
            rng.choice([-1, 1], size=(9, 2, 32)),
            rng.integers(2, size=(16, 16, 2)),
        )
        saved = count(*data)
        net, total = compare(*data)
        np.testing.assert_array_equal(net, saved["net"])
        np.testing.assert_array_equal(total / 18, saved["oracle"])
        a[0, 1, 1, 1] = 3
        with self.assertRaises(ValueError):
            compare(*data)
