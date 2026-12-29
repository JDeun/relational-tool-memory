import unittest

import rtm_repair_memodaydory_sapphirebrookwren as k


class Cost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = k.c.fit(178356001)
        cls.params = k.train(178356001, cls.model, 64)

    def test_ceiling(self):
        p = self.params
        self.assertLessEqual(max(p[2], p[4]), p[0] + 1e-8)

    def test_direct(self):
        for i in range(8):
            k.trial(178356101 + i, i, self.model, self.params, 64)

    def test_shapes(self):
        (raw, u, pub), _ = k.samples(178356002, 4, 32, self.model)
        self.assertEqual(raw["joint"].shape, raw["independent"].shape)
        self.assertEqual(len(u), len(pub))
