import unittest

import numpy as np
from rtm_relay_protocol import Evidence, seed
from rtm_relay_world import Probe, World, result


class Tables(unittest.TestCase):
    def test_action(self):
        values = np.array([2, 0, 3, 0, 1, 3])
        self.assertEqual(result(values), [1, 3])
        for i, b in enumerate(values):
            t = Probe(values)
            self.assertEqual(t(i), b)
            with self.assertRaises(ValueError):
                t(0)
        with self.assertRaises(ValueError):
            Probe(values)(-1)

    def test_shared_world(self):
        self.assertEqual(result(np.array([2, 2, 0, 1, 3, 0])), [3, 3])

    def test_ledger(self):
        e = Evidence(
            np.zeros((2, 2), int), np.zeros((2, 6, 3), int), np.zeros((2, 2, 3), int)
        )
        w = World(e, np.zeros((2, 6), int), np.zeros(2, int), np.array([1, 4]))
        early = w.ledger(True)
        self.assertEqual(early.audit.sum(), 2)
        self.assertEqual(w.ledger(False).audit.sum(), 0)
        self.assertTrue(np.array_equal(early.audit, w.ledger(True).audit))

    def test_splits(self):
        self.assertEqual(len({seed(r, i) for r in (1, 2) for i in range(8)}), 16)
