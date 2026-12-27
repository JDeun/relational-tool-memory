import unittest

import rtm_repair_memodaydory_motacilla as t


class Edits(unittest.TestCase):
    def test_flat(self):
        self.assertEqual([t.weight(i, t.Q(1, 8), t.Q(1, 2)) for i in range(4)], [1] * 4)

    def test_one(self):
        z = (4, 5, 6)
        state, n = t.change(t.build(z), z, 5)
        self.assertEqual(n, 1)
        self.assertEqual(state, t.build((5, 5, 6)))
