import unittest

import numpy as np
import rtm_repair_memodaydory_greenvalleydove as d


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 231566001
        cls.fit = d.train(cls.seed)
        cls.params = d.unpack(cls.fit["params"])

    def test_seed(self):
        self.assertEqual(len(set(d.schedule())), 42)
        self.assertEqual([q[2] for q in d.schedule()][:7], list(d.ARMS))

    def test_worker(self):
        for k, n in [(0, 32), (3, 256), (7, 1024)]:
            results = {}
            for arm in d.ARMS:
                row, times = d.episode(
                    self.seed + 100 * k, k, n, *self.params, arm, True
                )
                self.assertEqual(len(times), 9)
                self.assertEqual(len(row[0]), 64)
                self.assertLessEqual(max(row[1][8:11]), row[1][4])
                self.assertEqual(row[1][-1], 384)
                self.assertGreater(min(times), 0)
                results[arm] = row
            d.compare(results)

    def test_ranking(self):
        v = d.trace_review(self.seed, 0)
        self.assertEqual(len(v), 5)
        self.assertEqual(v["refit"][4:], v["influence"][4:])

    def test_reuse(self):
        light = d.train(self.seed)
        self.assertEqual(light["params"][:-1], self.fit["params"][:-1])
        self.assertEqual(light["params"][-1], [])

    def test_same_history(self):
        self.assertEqual(d.snapshot([np.array([1, 2])]), d.snapshot([np.arange(1, 3)]))
        self.assertNotEqual(d.snapshot([np.array([1, 2])]), d.snapshot([np.arange(2)]))

    def test_link(self):
        self.assertEqual(len(d.linked(self.seed, 0, 256, self.params)), 64)

    def test_diagnostics(self):
        for arm in d.ARMS:
            clock = []
            _, tm = d.episode(self.seed, 0, 256, *self.params, arm, True, clock)
            self.assertEqual(len(clock), 5)
            self.assertLessEqual(clock[1], clock[0])
            self.assertLessEqual(clock[0], tm[3])
            self.assertLessEqual(clock[2], tm[1])
