import unittest

import numpy as np
import rtm_repair_memofieldshift_score as s
from test_repair_memofieldcheck_score import example


class Checks(unittest.TestCase):
    def test_equal(self):
        d = example()
        d["margins"] = d["vote"].astype(float)
        a = s.p.policy(d)
        a["accept"][..., :] = 1
        y = s.evaluate(d, a)
        np.testing.assert_array_equal(y["keep"], False)
        np.testing.assert_array_equal(y["mixed"], False)
        np.testing.assert_array_equal(y["gain"], 0)

    def test_mix(self):
        d = example()
        d["margins"] = d["vote"].astype(float)
        z = s.p.policy(d)
        g = s.evaluate(d, z)["overall"]
        np.testing.assert_allclose(g[0, 0, 0, 0, 0, 3], [0.775, 0.55, 0.775, 0.55, 1])
        np.testing.assert_allclose(g[1, ..., 2, :, :, :], g[0, ..., 2, :, :, :])
