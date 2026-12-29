import unittest

import numpy as np
import rtm_repair_memodaydory_redpineprinia as a


class Cross(unittest.TestCase):
    def test_columns(self):
        req = {"past": np.array([1, 0, 1]), "peers": np.array([0, 0, 1])}
        reader = {"past": 0, "peers": 1}

        def check(r, q):
            return np.repeat(
                np.array([q[0] == r, True, r == 1])[:, None, None], 2, axis=-1
            )

        z = a.compare(req, reader, check, np.array([1, 0, 2]))
        self.assertEqual(
            z,
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 1, 1, 0, -2],
                [1, 0, 1, 0, 0, 1, 1, 0],
                [0] * 8,
            ],
        )
        with self.assertRaises(AssertionError):
            a.compare(req, reader, check, np.array([1, 0, 0]))
