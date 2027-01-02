import unittest

import numpy as np
import rtm_repair_memodaydory_cinderhillchat as j


class TestGuard(unittest.TestCase):
    def test_all(self):
        model = j.b.fit(165956001)
        for k in j.a.CASES:
            item = j.trial(165956100 + k, k, model, 64)
            self.assertEqual(item["groups"]["flat"][0][3], 0)

    def test_contract(self):
        a, b, c = np.indices((8, 8, 8)).reshape(3, -1)
        out = j.guard(a, b, c)
        np.testing.assert_array_equal(out, j.direct(a, b, c))
        self.assertTrue(np.all((b != c) | (out == c)))
        self.assertTrue(np.all((b == c) | (out == a)))

    def test_idempotent(self):
        a, b, c = np.indices((8, 8, 8)).reshape(3, -1)
        y = j.guard(a, b, c)
        np.testing.assert_array_equal(y, j.guard(y, b, c))
