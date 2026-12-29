import unittest

import numpy as np
import rtm_repair_memodaydory_lindenplover as h


class Revision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coef = h.e.train(169556001)[0]

    def test_identical(self):
        for k in range(8):
            data, err = h.trial(169556010 + k, k, self.coef, 80)
            self.assertLess(err, 2e-12)
            self.assertEqual(data["external"], data["memory"])

    def test_single_call(self):
        job = h.d.Joint(169556020, 5, 16)
        h.exercise(job, self.coef, "memory")
        with self.assertRaises(AssertionError):
            job.ask(np.zeros(32, int))

    def test_measure(self):
        self.assertEqual(len(set(h.schedule())), 48)
        for k, arm in enumerate(h.ARMS):
            row = h.exercise(h.d.Joint(169556030 + k, k, 36), self.coef, arm)
            self.assertEqual(len(row[0]), 8)

    def test_individual(self):
        data, _ = h.trial(169556041, 3, self.coef, 60)
        for val in data.values():
            self.assertEqual(sum(z[0] for z in val[4]), 120)
