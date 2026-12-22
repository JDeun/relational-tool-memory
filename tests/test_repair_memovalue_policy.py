import unittest

import numpy as np
import rtm_repair_memovalue_policy as p
from test_repair_memopriority_policy import example
from test_repair_memoskip_policy import example as earlier


def panel():
    x = example()[0]
    a = earlier()
    b = p.panel(x, p.new.actions(x), "previous feedback")
    c = p.panel(a, p.old.actions(a), "feedback")
    return {
        **{k: np.stack([c[k], b[k]]) for k in c},
        "rates": p.RATES,
        "options": np.array(p.OPTIONS),
        "readers": np.array(p.NAMES),
    }


class HistoryTest(unittest.TestCase):
    def test_shape(self):
        z = panel()
        self.assertEqual(z["first"].shape, (2, 2, 2, 32, 8, 2, 2))
        np.testing.assert_array_equal(z["first"][..., 0], z["first"][..., 1])
        np.testing.assert_array_equal(z["last"][..., 0, :], z["last"][..., 1, :])

    def test_mismatch(self):
        x = example()[0]
        z = p.new.actions(x)
        z["repeat"][:, 0] = ~z["repeat"][:, 0]
        with self.assertRaises(AssertionError):
            p.panel(x, z, "previous feedback")
