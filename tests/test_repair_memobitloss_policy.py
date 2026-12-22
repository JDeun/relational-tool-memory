import unittest

import numpy as np
import rtm_repair_memobitloss_policy as p
from test_repair_memogapcheck_policy import sample


class Read(unittest.TestCase):
    def test_same_input(self):
        h, d, x, a = sample()
        z = p.build(d, h, {"choice": np.stack([a["choice"]] * 2)}, [x, x])
        self.assertEqual(z["decisions"].shape, (2, 2, 8192, 2, 8, 2))
        np.testing.assert_equal(z["decisions"][:, 0], z["decisions"][:, 1])
        self.assertTrue(((z["prob"] > 0) & (z["prob"] < 1)).all())
