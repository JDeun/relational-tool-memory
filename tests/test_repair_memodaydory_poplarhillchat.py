import unittest

import rtm_repair_memodaydory_poplarhillchat as t


class Update(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.b.a.c.fit(181356001)
        cls.params = t.b.training(181356001, cls.trained[0], 4096)

    def test_count(self):
        data = t.probe(181356101, t.RATES[0], self.trained[0], self.params, 128)
        r, w, other = t.combine(*data, self.params)
        self.assertEqual(len(r), 292)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertTrue((other["grid"] >= 0).all())

    def test_loss(self):
        x = t.np.array([0.25, 0.75])
        f = t.np.array([0, 1])
        out = t.losses((f, x, 1 - x), [t.np.full(2, 0.5)])
        self.assertAlmostEqual(out[0], t.np.log(2))

    def test_expansion(self):
        for k in range(8):
            t.trial(181356201 + k, k, self.trained, self.params, 64)
