import unittest

import numpy as np
import rtm_repair_memodaydory_winterbrookfinch as m


class TestSwitch(unittest.TestCase):
    def test_proof(self):
        self.assertEqual(m.proof(), ["21/100", "9/100"])

    def test_rates(self):
        np.testing.assert_allclose(m.odds(np.arange(1, 6)), [2 / 3, 3, 1, 1, 1])

    def test_restore(self):
        rng = np.random.default_rng(164156001)
        x = m.Archive(rng, np.ones((16, 64), int))
        v = x.ask(False)
        x.ask(True)
        np.testing.assert_array_equal(v, x.ask(False))

    def test_compare(self):
        for k in m.a.CASES:
            self.assertLess(m.trial(164156100 + k, k, 64)["error"], 2e-12)
