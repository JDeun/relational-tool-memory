import unittest

import rtm_repair_memodaydory_lakewoodkite as h


class TestCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kinds = {k: h.train(161556001, k) for k in ("memory", "count", "moment")}
        cls.maps = {key: h.prepare(kinds[h.name(key)], key) for key in h.ARMS}

    def test_exact(self):
        for k in h.a.CASES:
            z, err = h.trial(161556100 + k, k, self.maps, 64)
            self.assertLess(err, 2.0e-12)
            self.assertEqual(z["memory"], z["fast"])

    def test_counts(self):
        self.assertEqual(len(set(h.schedule())), 48)

    def test_serialize(self):
        for m in self.maps["memory"]:
            self.assertEqual(h.pack(m[1]), h.pack(h.unpack(h.pack(m[1]))))

    def test_time(self):
        for j, key in enumerate(h.ARMS):
            row = h.exercise(h.g.job(161556200 + j, j, 64), self.maps[key][j], key)
            self.assertEqual(len(row[0]), 8)
