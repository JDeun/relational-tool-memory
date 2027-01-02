import unittest

import numpy as np
import rtm_repair_memodaydory_sunbaythrush as d


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 227566001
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
                self.assertEqual(row[1][-1], 384)
                self.assertGreater(min(times), 0)
                results[arm] = row
            d.compare(results)

    def test_partition(self):
        req = np.repeat(np.array([1, 1, 0, 1], bool), 2)
        select = np.repeat(np.array([0, 1, 0, 0], bool), 2)
        for both in (True, False):
            cells = list(d.partition(select, req, both))
            selected = np.sort(np.concatenate([i[m] for _, i, m in cells]))
            np.testing.assert_array_equal(selected, np.flatnonzero(req))
            self.assertEqual(sum(len(i) for _, i, m in cells), 6 * (1 + both))

    def test_ranking(self):
        v = d.trace_review(self.seed, 0)
        self.assertEqual(len(v), 4)
        self.assertEqual(v["refit"][4:], v["influence"][4:])

    def test_reuse(self):
        light = d.train(self.seed, False)
        self.assertEqual(light["params"][:-1], self.fit["params"][:-1])
        self.assertEqual(light["params"][-1], [])

    def test_same_history(self):
        self.assertEqual(d.snapshot([np.array([1, 2])]), d.snapshot([np.arange(1, 3)]))
        self.assertNotEqual(d.snapshot([np.array([1, 2])]), d.snapshot([np.arange(2)]))

    def test_early_exit(self):
        model, settings, policy = self.params
        for mean, reference in [(0.0, "four"), (-0.1, "four"), (0.01, "memory")]:
            plans = [policy[0], np.array(mean)]
            q = d.episode(self.seed, 0, 32, model, settings, plans, "short")[0]
            gold = d.episode(self.seed, 0, 32, model, settings, plans, reference)[0]
            self.assertEqual(q, gold)
