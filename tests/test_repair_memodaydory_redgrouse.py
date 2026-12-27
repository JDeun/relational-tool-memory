import unittest

import rtm_repair_memodaydory_redgrouse as r


class Channels(unittest.TestCase):
    def test_sum(self):
        for m in r.GRID:
            self.assertAlmostEqual(sum(r.calibration(m)), 1.0)

    def test_cheap(self):
        model = (0.25, 0.5)
        v, t = r.plan(model, "0000")
        self.assertAlmostEqual(v, 4.0)
        self.assertAlmostEqual(r.replay(model, "0000", t)[1]["Z"][-1], 1.0)

    def test_oracle(self):
        for m in r.GRID:
            v, rules = r.plan(m, "011")
            self.assertAlmostEqual(v, r.replay(m, "011", rules)[0])
            self.assertGreaterEqual(v + 1e-12, r.plan(m, "011", schedule=(1, "Z"))[0])
