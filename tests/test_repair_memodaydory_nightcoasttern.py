import unittest

import rtm_repair_memodaydory_nightcoasttern as h


class TestCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maps = h.prepare(h.train(163556001))

    def test_exact(self):
        for k in h.a.CASES:
            z, err = h.trial(163556100 + k, k, self.maps, 64)
            self.assertLess(err, 2.0e-12)
            self.assertEqual(z["memory"], z["residual"])

    def test_counts(self):
        self.assertEqual(len(set(h.schedule())), 48)

    def test_serialize(self):
        for m in self.maps:
            self.assertEqual(h.pack(m[1]), h.pack(h.unpack(h.pack(m[1]))))

    def test_time(self):
        for j, key in enumerate(h.ARMS):
            row = h.exercise(h.job(163556200 + j, j, 64), self.maps[j], key)
            self.assertEqual(len(row[0]), 8)
