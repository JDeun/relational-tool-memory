import unittest

import rtm_repair_memodaydory_glossyibis as g


class Correction(unittest.TestCase):
    def test_retained(self):
        log = next(g.f.logs())
        self.assertEqual(g.flip(log)[1:], log[1:])
        self.assertEqual(g.flip(g.flip(log)), log)
