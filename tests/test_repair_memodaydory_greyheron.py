import unittest

import rtm_repair_memodaydory_greyheron as t


class Timing(unittest.TestCase):
    def test_empty_event(self):
        self.assertEqual(t.Tree([None, None]).read(), (512**2,) * 4)

    def test_orientation(self):
        a = (1, "V", 1)
        b = (-1, "C", -1)
        self.assertEqual(t.Tree([a, b]).read(), t.replay([a, b]))
        self.assertNotEqual(t.Tree([a, b]).read(), t.replay([b, a]))
