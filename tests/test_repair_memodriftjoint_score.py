import unittest

import numpy as np
from rtm_repair_memodriftjoint_policy import env
from rtm_repair_memodriftprobe_policy import generate


class TestChange(unittest.TestCase):
    def test_rates(self):
        reference = generate(811901, refresh=0.25, uniform=0.125, error=0.1875)
        candidate = env()
        for a, b in zip(reference, candidate, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(generate(811901)[1], candidate[1]))
