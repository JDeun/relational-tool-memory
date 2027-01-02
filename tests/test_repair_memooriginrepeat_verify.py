import unittest

import numpy as np
from rtm_repair_memooriginrepeat_verify import audit


class FixedBudget(unittest.TestCase):
    def test_no_optional_stopping(self):
        with self.assertRaises(ValueError):
            audit({"counts": np.ones((8, 8, 4), int)}, {})
