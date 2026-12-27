import unittest

import rtm_repair_memodaydory_hermitbird as h


class Observation(unittest.TestCase):
    def test_sources(self):
        for c, g in h.m.WORLDS:
            for e, d, f in h.p.product(h.m.SIGNS, repeat=3):
                tool = h.Tool(c, g, e, d, f)
                r = -tool.execute(-1)
                a = tool.clamp()
                v = -tool.verify()
                x, y = h.m.emit((c, g), e, d, f)
                self.assertEqual((r, v, a), (x, y["V"], y["C"]))

    def test_edit(self):
        log = ((1, "V", -1), (-1, "C", 1))
        other = h.toggle(log)
        self.assertNotEqual(h.replay(log), h.replay(other))
        self.assertEqual(h.toggle(other), log)
