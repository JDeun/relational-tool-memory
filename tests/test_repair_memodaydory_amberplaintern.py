import unittest

import rtm_repair_memodaydory_amberplaintern as e


class TestCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = e.d.fit(159256001, n=1024)

    def test_sequence(self):
        for k in e.c.CASES:
            data, err = e.trial(159256100 + k, k, self.trained, 64)
            self.assertLess(err, 2e-12)
            self.assertEqual(data["direct"], data["memory"])

    def test_ask_once(self):
        j = e.c.Job(159256300, 128, 2)
        model = e.prepare(self.trained, "memory")
        states, _ = e.exercise(j, model, "memory", True)
        self.assertTrue((states[0][3] != states[1][3]).any())
        self.assertEqual(j.calls, 128)

    def test_schedule(self):
        self.assertEqual(len(set(e.schedule())), 48)

    def test_worker(self):
        j = e.c.Job(159256400, 64, 7)
        r = e.exercise(j, e.prepare(self.trained, "rule"), "rule")
        self.assertEqual(len(r[0]), 8)
