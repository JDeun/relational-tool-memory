import unittest

import numpy as np
import rtm_repair_memoparallelvalue_policy as p


class Persistence(unittest.TestCase):
    def test_prior(self):
        d = p.parent.policy({"cost": np.array([17, 70]) / 256, "rates": p.parent.RATES})
        x = p.policy(d)
        np.testing.assert_allclose(
            x["paired"], x["paired"].transpose(1, 0, 2)[:, :, ::-1], atol=1e-14
        )
        self.assertTrue((x["estimate"][1, 8] > x["estimate"][1, 0]).all())
        np.testing.assert_allclose(
            x["estimate"][2, 3], x["estimate"][2, [3, 4, 5, 6, 7], [0, 0, 0, 0, 0]]
        )
        np.testing.assert_allclose(x["prior"].reshape(3, 5, 5).sum(1), 0.2)
        np.testing.assert_allclose(x["prior"].reshape(3, 5, 5).sum(2), 0.2)
        np.testing.assert_allclose(x["action"][:, :, 3:], d["action"][:, :, 1:3])
        for i in range(5):
            np.testing.assert_allclose(
                x["action"][:, i * 5 : i * 5 + 5, 0], x["action"][:, :5, 0], atol=1e-14
            )

    def test_tie(self):
        x = p.route(
            np.array([[0.2, 0.2], [0.1, 0.4], [0.4, 0.1]]),
            np.full((3, 9, 5), 0.2),
            [17, 70],
        )
        np.testing.assert_array_equal(x[:, 0, 0], [[1, 0, 0], [0, 0, 1], [1, 0, 0]])
        y = p.route(np.array([[0.2, 0.2]]), np.full((3, 9, 5), 0.1), [17, 70])
        np.testing.assert_array_equal(y[0, 0, 0], [0, 0.5, 0.5])
