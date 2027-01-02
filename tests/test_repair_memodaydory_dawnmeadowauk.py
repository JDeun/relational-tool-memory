import unittest

import rtm_repair_memodaydory_dawnmeadowauk as r


class Temporal(unittest.TestCase):
    def test_guard(self):
        audit = r.Audit()
        with self.assertRaises(RuntimeError):
            audit.read()

    def test_live(self):
        s = 276166001
        weights, _ = r.f.develop(s + 30000, 1)
        model = r.b.reader(s + 40000, weights, 1)
        path = r.live(s, 4, "switch", True, r.j.h.fit(s), weights, model)
        with self.assertRaises(RuntimeError):
            path["audit"].read()
        report = r.grade(s, 4, "switch", True, path)
        self.assertEqual(len(path["audit"].read()), 24)
        self.assertEqual(report["scores"]["memory"], report["scores"]["direct"])
        if report["window"] is not None:
            self.assertEqual(report["window"]["slots"][0][3:5], [0, 0])
