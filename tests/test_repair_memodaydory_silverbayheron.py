import unittest

import rtm_repair_memodaydory_silverbayheron as g


class Routing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = g.a.c.fit(181556001)
        cls.net = g.train(181556001, cls.model, 0.2, 64)

    def test_routing(self):
        for k in range(8):
            r = g.trial(181556101 + k, k, self.model, 0.2, self.net, 96)
            probe, bypass, active = r["info"]["layer"]
            self.assertLessEqual(bypass, probe)
            self.assertEqual(bypass + active, 192)

    def test_gate_off(self):
        net = self.net[0], g.np.zeros_like(self.net[1])
        r = g.trial(181556201, 2, self.model, 0.2, net, 32)
        self.assertEqual(r["info"]["layer"], [0, 0, 64])

    def test_gate_shape(self):
        self.assertEqual(self.net[0].shape, (21, 32))
        self.assertEqual(self.net[1].shape, (53,))
