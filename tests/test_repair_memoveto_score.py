import unittest

import numpy as np
import rtm_repair_memoveto_score as s
from test_repair_memoaudit_policy import example


class Contrasts(unittest.TestCase):
    def test_decomposition(self):
        z = s.p.actions(example())
        y = s.evaluate(z)
        np.testing.assert_allclose(
            y["exposure"] + y["direction"],
            y["expected"][..., 1] - y["expected"][..., 4],
            atol=1e-14,
        )
        np.testing.assert_allclose(
            y["direction"][:, 0], -y["direction"][:, 1], atol=1e-14
        )

    def test_ignore(self):
        z = s.p.actions(example())
        z["opposite"].fill(0)
        z["paths"].fill(0)
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["exposure"], 0)
        np.testing.assert_array_equal(y["adjusted"], 1)
        self.assertFalse(y["passed"].any())

    def test_no_flip(self):
        z = s.p.actions(example())
        z["opposite"] = z["paths"][..., 1].copy()
        with self.assertRaises(ValueError):
            s.evaluate(z)
