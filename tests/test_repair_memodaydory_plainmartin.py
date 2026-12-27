import unittest

import rtm_repair_memodaydory_plainmartin as p


class Query(unittest.TestCase):
    def test_observation(self):
        seq = next(p.f.logs(("VN", "NC")))
        self.assertEqual(p.action(seq, 4), "NC")
        self.assertEqual(p.action(p.key(seq, 4), 4), "NN")
        self.assertEqual(len(p.key(seq, 2)), 2)
