import unittest

import rtm_repair_memodaydory_dowitcher_policy as p


class FieldTest(unittest.TestCase):
    def setUp(self):
        self.v = {
            "native": [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
            "removed": [[0, 1, 0, 1]] * 2,
            "tri": [0.4, 0.6, 0, 1],
            "l2": [1, 0, 1, 0],
        }

    def test_mask(self):
        def see(m):
            return p.restrict(self.v, m, 1)

        self.assertEqual(see("internal"), ((0, 0.6, 0, 1), 2))
        self.assertEqual(see("opposite"), ((0, 0.2, 0, 1), 1))
        self.assertEqual(see("commands"), ((0.5, 0.6, 0, 1), 2))
        self.assertEqual(see("endingOnly"), ((0, 1, 0.7, 0.8), 2))
        self.assertEqual(see("full"), ((0.5, 0.6, 0.7, 0.8), 2))
        self.assertEqual(see("removed"), ((0, 1, 0, 1), 3))

    def test_cal(self):
        cal = p.calibration([[0.75, 0.2], [0.29, 0.36]], [[0, 1], [0, 0]])
        self.assertEqual(cal[0][3], 1 / 3)
        self.assertEqual(cal[1][1], 2 / 3)
        self.assertEqual(cal[1][3], 0.5)
        self.assertEqual(p.initial(self.v["tri"], cal, "nominal"), (0.4, 0.6, 0, 1))

    def test_edges(self):
        self.assertEqual(p.exact((1, 1, 0, 0.5), 0.6, 1)[1], 0)
        self.assertEqual(p.exact((0.875, 0, 0, 0.625), 0.125, 0)[1], 2)
        self.assertEqual(p.exact((0.5, 0.9, 1, 0), 0.875, 1)[1], 1)
        self.assertEqual(p.exact((0, 1, 0, 1), 0.5, 0)[1], 1)
        self.assertEqual(p.exact((1, 0, 0, 1), 0.5, 0)[1], 2)

    def test_matched(self):
        ctx = p.g.Context(0.75, (0.125, 0.875), (0.125, 0.875), 0)

        def run(k):
            return p.compile_one(self.v, ctx, k, [[0.5] * 4] * 2)[0]

        for k in ("removed", "full", "early", "earlyDirect", "l2", "eager", "opposite"):
            for field in ("base", "early", "action", "post"):
                self.assertEqual(run("internal")[field], run(k)[field])
        self.assertEqual(run("internal"), run("fold"))
