import unittest

import rtm_repair_memodaydory_limegrovehawk as t


class Edits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.a.c.fit(180356001)
        cls.params = t.fit(180356001, cls.trained, 48)

    def test_cap(self):
        self.assertLessEqual(self.params[2], self.params[0] + 1e-8)

    def test_arms(self):
        for k in range(8):
            r = t.trial(180356101 + k, k, self.trained, self.params[1], 64)
            self.assertEqual(sum(r["info"]["original"]), 128)

    def test_undo(self):
        w = t.job(180356201, 3, 10).observe()
        t.np.testing.assert_array_equal(t.edit(t.edit(w)).z.old, w.z.old)
