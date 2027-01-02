import unittest

import rtm_repair_memodaydory_tinmartin as t


class Probe(unittest.TestCase):
    def test_counts(self):
        self.assertTrue(all(min(v["answers"]) >= 2 for v in t.study().values()))
        self.assertEqual(t.trial(0), t.trial(3))
