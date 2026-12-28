import unittest

import numpy as np
import rtm_repair_memodaydory_crestlark as q


class Bootstrap(unittest.TestCase):
    def test_block(self):
        a, b, _c = q.ARMS
        item = {"scores": {a: [0, 0, 502], b: [0, 0, 500]}, "count": {a: 3, b: 12}}
        data = [[item] * 8 for _ in range(4)]
        x = q.paired(data, np.array([[0, 0, 1, 3], [0, 2, 2, 2]]), b)
        self.assertEqual(x["upper"], 0.25)
        self.assertEqual(x["lower"], 200 / 1024)
        self.assertEqual(x["loeo"], x["lower"])
