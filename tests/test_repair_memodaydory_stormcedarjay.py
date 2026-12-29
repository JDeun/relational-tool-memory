import unittest

import rtm_repair_memodaydory_stormcedarjay as b


class Safety(unittest.TestCase):
    def test_pair(self):
        x = b.np.array([True, False, True, True])
        self.assertEqual(b.combine(x, x).tolist(), [False, False, True, True])

    def test_scale(self):
        e = 1e-12
        p = [0.5 - 0.75 * e, 0.5 + 0.75 * e, 0, 0, 0]
        y = b.np.tile(b.np.arange(5), (2, 1))
        out = [
            b.a.f.vote(y, b.np.asarray([p, [q, 1 - q, 0, 0, 0]]))[0] for q in (0.6, 0.7)
        ]
        self.assertEqual(out, [0, 1])
        self.assertFalse(b.test(b.np.asarray([p]))[1][0])

    def test_cases(self):
        trained = b.a.c.fit(180556001)
        for k in range(8):
            b.trial(180556101 + k, k, trained, 0.17, 64)
