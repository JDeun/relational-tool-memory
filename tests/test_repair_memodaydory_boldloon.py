import unittest

import rtm_repair_memodaydory_boldloon as t


class ExactAction(unittest.TestCase):
    def test_units(self):
        z = t.np.ones((6, 2, 4), dtype=object) * 10**25
        z[-1, 0, 3] += 1
        self.assertEqual(t.utility(z).argmax(1).tolist(), [5, 5])

    def test_forms(self):
        fields, _ = t.s.scene(t.np.random.default_rng(8020075), (5, 0.6, 0.3))
        self.assertEqual(len(t.allrows(fields)), 9)
