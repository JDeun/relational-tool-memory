import unittest

import rtm_repair_memodaydory_blueheron as b


class Undo(unittest.TestCase):
    def test_resurrect(self):
        h = ((0, 1), (0, 0))
        s, t = b.audit(h, (0, 0), 0)
        self.assertEqual(s[1:3], (0, 0))
        self.assertEqual(t[1:3], (64, 0))

    def test_confirm(self):
        s, t = b.audit(((3, 0),), (0, 0), 1)
        self.assertNotEqual(s, t)
