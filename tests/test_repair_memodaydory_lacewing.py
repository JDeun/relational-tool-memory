import unittest

import rtm_repair_memodaydory_lacewing as m


class RateTests(unittest.TestCase):
    def test_neutral(self):
        self.assertEqual(m.mean(m.initial(())), 0)
        self.assertEqual(m.step(m.initial(), 0), m.initial())

    def test_likelihood(self):
        x = m.View(0.3, 0.3, 1, -1, True)
        self.assertEqual(m.infer(x, 0.3, 1, -1)[1], 0)
        self.assertAlmostEqual(m.infer(x, 0.3, 2, 1)[1], m.C * m.R)

    def test_unpaid(self):
        x = m.View(0.5, 0.5, 1, 1, True)
        self.assertEqual(m.select(x, 1.0, True), 0)

        class Check:
            def __getitem__(self, i):
                if i:
                    raise ValueError("no such reply")
                return 0

        row = m.evaluate("mix", 0.1, [(x, Check())])[0][0]
        self.assertEqual(row, (0, m.R, 0, 0))

    def test_transforms(self):
        f = m.initial()
        d = m.initial(expanded=True)
        for e in (0.25, -0.5, 0.0, 0.8):
            f = m.step(f, e)
            d = m.step(d, e, expanded=True)
            for (w, s), (a, b) in zip(f, d, strict=True):
                self.assertAlmostEqual(w, a + b)
                self.assertAlmostEqual(s, a - b)

    def test_denominator(self):
        f = m.step(m.initial(), 0.5)
        self.assertGreater(m.step(f, 0.5)[0][0], 0.25)
        self.assertEqual(m.step(f, 0.5, equal=True)[0][0], 0.25)

    def test_error(self):
        with self.assertRaises(ValueError):
            m.likelihood(None, 2, 2)

    def test_equal_evidence(self):
        x = m.View(0.625, -0.625, 1, -1, False)
        self.assertEqual(m.select(x, 0.5), 0)
        self.assertAlmostEqual(m.infer(x, 0.25, 0, 0)[0], m.R * 0.625)
