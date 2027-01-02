import unittest

import rtm_repair_memodaydory_triller as t


class Transfer(unittest.TestCase):
    def test_shapes(self):
        self.assertFalse(set(t.SEEDS) & set(t.h.SEEDS))
        p = t.h.b.parameters(t.h.b.LAWS["split"])
        self.assertEqual((p.now, p.past), (0.28125, 0.5625))

    def test_two_noise_levels(self):
        p = t.h.b.parameters(t.h.b.LAWS["noise"])
        self.assertEqual(p.past, p.now)
        self.assertEqual(p.past, 0.25)
