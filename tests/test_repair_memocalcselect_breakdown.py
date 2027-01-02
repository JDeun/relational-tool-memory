import unittest

import numpy as np
import rtm_repair_memocalcselect_breakdown as b
from test_repair_memoeditmap_results import get


class Split(unittest.TestCase):
    def test_groups(self):
        scores = b.split()
        np.testing.assert_allclose(
            (scores[0] + 3 * scores[1]) / 4, get(7838)["overall"], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(scores[0, :, :, 5], 0.5)

    def test_same_order_for_identical_observations(self):
        import rtm_repair_memocalcvalue_policy as p

        z = get(7825)
        z["margins"][:, ::4, 1, 0] = z["margins"][:, ::4, 0, 0]
        order = p.policy(get(7822), z)["order"]
        np.testing.assert_array_equal(order, get(7831)["order"])
