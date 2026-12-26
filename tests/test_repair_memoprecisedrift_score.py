import unittest

import numpy as np
import rtm_repair_memoprecisedrift_score as s


class Tests(unittest.TestCase):
    def test_constant(self):
        y = s.evaluate({"vote": np.zeros((2, 64, 2, 2, 2, 17))}, s.p.policy())
        np.testing.assert_allclose(y["groups"], 0.5)
        self.assertFalse(y["keep"].any())

    def test_bad(self):
        with self.assertRaises(ValueError):
            s.evaluate({}, {"action": np.zeros(1)})
