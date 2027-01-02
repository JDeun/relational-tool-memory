import unittest

import rtm_repair_memodaydory_elk as e


class Decision(unittest.TestCase):
    def test_columns(self):
        a, z, b, q = e.views((1, 1, 1, 1))
        self.assertEqual(tuple(b), a)
        self.assertEqual(q, (1, 1, 1, 1))
        self.assertFalse(any(any(col) for col in z))

    def test_joint(self):
        # Independent majorities can disagree with the most frequent pair.
        w = [4, 3, 2, 1]
        a, _, _, _ = e.views((1, 2, 0, 2))
        self.assertEqual(e.vote(a, w), 0)
        self.assertEqual(e.joint((1, 2, 0, 2), w), 1)
        self.assertEqual(e.joint((3, 2, 1, 0), (1, 1, 1, 1)), 0)

    def test_bits(self):
        self.assertEqual(e.minimum(["0011", "0101"], 4), {"distinct": 4, "bits": 2})
        self.assertEqual(e.minimum(["00001111"], 4)["bits"], 0)
        self.assertEqual(e.minimum(["00010012"], 4)["bits"], 2)
