import unittest

import numpy as np
import rtm_repair_memodaydory_jasperauk as t


class Retention(unittest.TestCase):
    def test_once(self):
        a = np.array([0.25, -1.0, 0.5])
        r = t.Recurrent(None, (None, np.zeros((1,))), a)
        with self.assertRaises(ValueError):
            r.answer()
        with self.assertRaises(ValueError):
            r.carry(None, t.decay)
        r.done = True
        np.testing.assert_equal(r.carry(None, t.decay), a)
        with self.assertRaises(ValueError):
            r.carry(None, t.decay)

    def test_shape(self):
        r = t.Recurrent(None, (None, np.zeros(16)), np.ones(3))
        self.assertEqual(r.s.size, 384)
        self.assertEqual(r.s.sum(), 3.0)
