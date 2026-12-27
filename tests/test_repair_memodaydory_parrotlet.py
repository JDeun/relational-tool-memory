import unittest
from random import Random

import rtm_repair_memodaydory_parrotlet as m


class LateQuery(unittest.TestCase):
    def test_unknown_codes(self):
        codes, fit = m.learn(Random(43509999))
        self.assertEqual(fit, codes)
        for c, u, b in m.j.MASKS:
            expected = m.j.task(c, u, b)
            for i, k in enumerate(codes):
                self.assertEqual(
                    m.route(i, (1, 1, 1), (c, u, b), fit, 3, True)[0], expected[k]
                )

    def test_shared(self):
        g, _, net, w = m.r.init(43509998)
        x = m.t.make(g, Random(43509998), range(9), 2)
        weights = {"shared": [m.r.rand(g, 1, 8), w]}
        predictions, err = m.predict(net, weights, x)
        self.assertLess(err, 1e-10)
        self.assertEqual(predictions["shared"][0].numel(), 36)
