import unittest

import numpy as np
import rtm_repair_memoskiptest_score as s
from test_repair_memopriority_policy import example


class BudgetTest(unittest.TestCase):
    def test_three_calls(self):
        z = s.p.actions(example()[0])
        z["repeat"].fill(False)
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["totalReduction"], 1 / 3)
        z["repeat"].fill(True)
        np.testing.assert_array_equal(s.evaluate(z)["totalReduction"], 0)

    def test_changed_order(self):
        z = s.p.actions(example()[0])
        z["readers"] = z["readers"][::-1]
        with self.assertRaises(ValueError):
            s.evaluate(z)
