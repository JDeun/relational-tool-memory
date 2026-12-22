import unittest

import numpy as np
import rtm_repair_memocalc_policy as p


class Choices(unittest.TestCase):
    def test_order(self):
        r = np.zeros((2, 2, 6, 2))
        r[0, 0, :, 0] = 3
        r[0, 1, :, 1] = 1
        r[1, :, :, 0] = 2
        np.testing.assert_array_equal(p.paired(r)[0], 2)
        np.testing.assert_array_equal(p.paired(r)[1], 0)

    def test_priority(self):
        x = np.zeros((2, 2, 19))
        x[:, 0, 0] = 3
        x[:, 0, 13] = -1
        x[:, 1] = -x[:, 0]
        s = np.zeros((2, 2, 3, 2))
        s[0, :, 0, :] = 1
        s[0, :, 1, 1] = 1
        data = {
            "trainKey": np.ones((480, 19)),
            "trainTarget": np.zeros(480),
            "coef": np.ones(10),
            "support": s,
            "testKey": x,
        }
        _c, v = p.controls(data)
        np.testing.assert_array_equal(v[:, 2], [0, 3])
        data["support"][0, :, 0, :] = 0
        self.assertEqual(p.controls(data)[1][0, 2], -1)

    def test_failure(self):
        with self.assertRaises(ValueError):
            p.policy({}, [])
