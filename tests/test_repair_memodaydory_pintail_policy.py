import unittest

import rtm_repair_memodaydory_pintail_policy as r
from rtm_repair_memodaydory_pintail_grade import ARMS, POLICIES


def example():
    pair = (0.2, 0.8, 0.1, 0.9)
    cal = (0.5,) * 8 + (1.0, 1.0, 0.1, 0.9, 0.5, 0.5)
    values = {k: pair for k in r.RAW}
    values.update(unknown=(True, False, False), lengths=(2, 4))
    for k in ("written", "native", "output", "mlp", "off0", "removed"):
        values[k] = ((0.1, 0.1, 0.0, 1.0), (0.8, 0.8, 0.0, 1.0))
    return values, cal


class Checks(unittest.TestCase):
    def test_stop_after_zero_and_one(self):
        v, c = example()
        v["tri"] = (0.5, 0.9, 0.99, 0.8)
        prior, order = r.prepare(v, 0.8, c, "internal")
        self.assertEqual(order, ())
        for act in range(4):
            for bit in (0, 1):
                y, route, work = r.decide(
                    v, "internal", c, order, prior, 0.8, (0.1, 0.9), act, bit
                )
                self.assertGreater(y, 0.5)
                self.assertEqual((route, work[:4]), (0, [0, 0, 0, 0]))
        y, route, work = r.decide(
            v, "internal", c, (0,), (0.9, 0.5, 0.1, 0.9), 0.1, (0.2, 0.8), 0, 1
        )
        self.assertGreater(y, 0.5)
        self.assertEqual(work[:4], [1, 0, 0, 1])

    def test_unseen_end_and_order(self):
        v, c = example()
        v["lin4"] = (0.9, 0.1, 0.2, 0.6)
        v["unknown"] = (True, True, True)
        self.assertEqual(r.prepare(v, 0.9, c, "internal")[0][2:], (0.2, 0.6))
        v["lengths"] = (1, 4)
        # B has posterior mass .6, yet A can stop on a strongly asymmetric ending.
        self.assertEqual(r.prepare(v, 0.6, c, "internal")[1], (0,))
        self.assertEqual(r.prepare(v, 0.6, c, "likely")[1], (1,))

    def test_calibrate(self):
        x = r.calibration([[0.9, 0.99]] * 20, [[1, 0]] * 20)
        self.assertEqual(x[8:10], (0.5, 1.0))
        self.assertGreater(x[10], x[-1])

    def test_all_paths(self):
        v, c = example()
        ctx = r.g.Context(0.6, (0.375, 0.625), (0.1, 0.9), 0)
        ref = r.compile_one(v, ctx, "internal", c)
        for k in ARMS:
            pred, scores, cost = r.compile_one(v, ctx, k, c)
            if k not in POLICIES:
                for f in ("base", "early", "action", "post"):
                    self.assertEqual(ref[0][f], pred[f])
            self.assertEqual(len(scores), 11)
            self.assertEqual(len(cost[0][0]), 5)
        self.assertEqual(ref[0], r.compile_one(v, ctx, "fold", c)[0])

    def test_unresolved_replace_or_finish(self):
        v, c = example()

        def run(k):
            return r.decide(v, k, c, (1,), (0.5, 0.5, 0.1, 0.9), 0.6, (0.1, 0.9), 0, 0)

        self.assertEqual(run("internal")[1:], (2, [1, 1, 2, 3, 1]))
        self.assertEqual(run("opposite")[1], 1)
        self.assertEqual(run("full")[2][1], 3)
        self.assertEqual(run("hidden")[2][1], 2)
        self.assertEqual(run("finish")[2][:4], [2, 0, 0, 2])
        self.assertEqual(run("adaptive0")[1], 3)
        v["unknown"] = (True, False, True)
        self.assertEqual(run("full")[2][1], 7)
