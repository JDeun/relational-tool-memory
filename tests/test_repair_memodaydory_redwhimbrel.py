import unittest

import numpy as np
import rtm_repair_memodaydory_redwhimbrel as r


class Evidence(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(
            r.exact(), ["1/2", "2/5", "8/15", "10/21", "3/5", "12/25", "3/5", "9/20"]
        )

    def test_agreement(self):
        for l, e in [
            ([0.5, 1.5], 0.2),
            ([2.0, 2.0], 0.4),
            ([0.1, 0.2], 0.0),
            ([0.3, 0.6], 1.0),
        ]:
            p, x, _ = r.mix(np.array([[0.5, 0.5]]), np.array([l]), e)
            np.testing.assert_allclose(p, x)
