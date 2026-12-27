import unittest

import rtm_repair_memodaydory_greyhawk as m


class Signatures(unittest.TestCase):
    def test_hidden(self):
        self.assertEqual(m.answers(0, 0, 0, 1, 1, 1), m.answers(0, 0, 1, 1, 1, 1))
        self.assertNotEqual(m.answers(0, 0, 0, 1, 0, 1), m.answers(0, 0, 1, 1, 0, 1))

    def test_counts(self):
        self.assertEqual(m.experiment(1, False, True)["states"], 24)
        self.assertEqual(m.experiment(1, True, False)["states"], 12)
