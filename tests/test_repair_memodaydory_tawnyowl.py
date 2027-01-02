import unittest

import rtm_repair_memodaydory_tawnyowl as t


class Repair(unittest.TestCase):
    def test_conflict(self):
        events = [(1, 0), (1, 1), (2, 0)]
        rows = t.revision(events, (0, 0, 0))
        self.assertEqual(rows[0][0][1], (0, 0))
        self.assertEqual(rows[1][0][1], (0, 4))

    def test_prior(self):
        self.assertEqual(t.selected(t.p.START), 0)
        self.assertEqual(t.selected(t.replay([(1, 1)] * 8)), 4)
        self.assertEqual(t.weights(t.counts([])), t.p.START)
