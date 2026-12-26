import unittest

import rtm_repair_memodaydory_magnolia as m


class TestProfiles(unittest.TestCase):
    def test_analytic(self):
        moments = (0.25, -0.5, 0.125)
        for source in [(1, 1), (-1, 0), (0.5, -0.5)]:
            hist = [m.expected(moments, m.linear(source, p)) for p in m.ARMS]
            self.assertEqual(m.fit(hist, source)[0], moments)

    def test_projection(self):
        self.assertEqual(m.project((-2, 2, -2)), (-1, 1, -1))
        self.assertEqual(m.empirical((1, 1, 1, 1)), (0, 0, 0))

    def test_unseen(self):
        with self.assertRaises(ValueError):
            m.pilot("1")
        with self.assertRaises(ValueError):
            m.histogram("012034")
