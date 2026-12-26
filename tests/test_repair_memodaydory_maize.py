import unittest

import rtm_repair_memodaydory_maize as m


class TestMixture(unittest.TestCase):
    def test_passive_prior(self):
        self.assertEqual(m.moments(m.ROOT), (14, 7, 7, 7))
        self.assertEqual(m.evidence(m.ROOT, 0, 1)[0], 8)
        self.assertEqual(m.evidence(m.ROOT, 3, -1)[0], 6)
        with self.assertRaises(ValueError):
            m.evidence(m.ROOT, 6, 1)

    def test_dominance(self):
        a = (5, 0, 0, 0)
        b = (4, 0, 0, 0)
        c = (3, 4, 0, 0)
        self.assertEqual(m.keep([a, b, c, a]), (c, a))

    def test_partition(self):
        for arm in range(6):
            a = m.evidence(m.ROOT, arm, -1)
            b = m.evidence(m.ROOT, arm, 1)
            self.assertTrue(all(x + y == 16 for x, y in zip(a, b, strict=True)))
