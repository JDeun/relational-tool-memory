import unittest

import rtm_repair_memodaydory_sunfieldtern as c


class Repair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = c.a.c.fit(180756001)

    def test_edit_set(self):
        w = c.t.job(180756201, 1, 96).observe()
        choices = c.np.stack([v.z.old.sum(0) for v in c.edits(w)])
        for k in range(4):
            self.assertTrue((choices == c.t.edit(w, k).z.old.sum(0)).any(0).all())

    def test_certificate(self):
        for k in range(8):
            r = c.trial(180756101 + k, k, self.trained, 0.26, 64)
            self.assertEqual(r["info"]["drift"][:2], [0, 0])

    def test_same(self):
        arr = c.np.ones((3, 3, 2)) * 0.8
        terms = [(c.np.eye(2), c.np.eye(2))]
        weak, strong = c.compute(arr, terms)
        self.assertTrue(weak.all() and strong.all())
