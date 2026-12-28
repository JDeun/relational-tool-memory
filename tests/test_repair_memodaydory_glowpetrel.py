import unittest

import rtm_repair_memodaydory_glowpetrel as g


class Alphabet(unittest.TestCase):
    def test_limits(self):
        for t in g.FULL:
            buf = g.encode((t,) * 12)
            self.assertEqual(len(buf), 6 if 0 in t else 4)
            with self.assertRaises(ValueError):
                g.decode(buf[:-1])

    def test_boundary(self):
        self.assertEqual(
            g.decode((g.LIMIT - 1).to_bytes(4, "big"))[0], (g.SHORT[-1],) * 12
        )
        with self.assertRaises(ValueError):
            g.decode(bytes([255]) * 6)
