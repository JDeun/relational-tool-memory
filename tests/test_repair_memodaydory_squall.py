import unittest

import rtm_repair_memodaydory_squall as s


class TestSquall(unittest.TestCase):
    def test_recovery(self):
        for w, cov in [((8, 0, 0, 8), 64), ((0, 8, 8, 0), -64), ((4, 4, 4, 4), 0)]:
            self.assertEqual(s.moments(w), (8, 8, cov))
            self.assertEqual(s.restore(8, 8, cov), w)
        self.assertEqual(s.restore(3, 6, 14), (9, 4, 1, 2))
        self.assertEqual(s.moments((9, 4, 1, 2)), (3, 6, 14))
        with self.assertRaises(ValueError):
            s.restore(3, 6, 0)

    def test_likelihoods(self):
        w = (1, 2, 3, 4)
        self.assertEqual(s.branches(w, "Z"), ((11, 18, 15, 28), (5, 14, 33, 36)))
        self.assertEqual(s.branches(w, "E"), ((14, 20, 42, 40), (2, 12, 6, 24)))

    def test_stop_tie(self):
        w = (1, 1, 1, 1)
        no_probes = s.optimize(w, 4, 0)
        self.assertEqual(no_probes.answer, 0)
        self.assertEqual(no_probes.score.hits, 256)
        self.assertEqual(no_probes.score.checks, 0)
        tied = s.optimize(w, 8, 1)
        self.assertEqual(tied.action, "stop")
        self.assertEqual(tied.best(), ("stop", "Z"))

    def test_one_check(self):
        plan = s.optimize((1, 1, 1, 1), 4, 1)
        self.assertEqual(plan.action, "Z")
        self.assertEqual([part.answer for part in plan.children], [0, 1])
        self.assertEqual(plan.score, s.Score(72 * 64, 64))
        tie = s.optimize((1, 0, 0, 1), 4, 1)
        self.assertEqual(tie.best(), ("Z", "E"))
        self.assertEqual(tie.action, "Z")

    def test_enumeration(self):
        self.assertEqual(len(list(s.enumerate_plans(1, 0))), 2)
        self.assertEqual(len(list(s.enumerate_plans(1, 1))), 10)
        self.assertEqual(len(list(s.enumerate_plans(1))), 202)
        w = (9, 4, 1, 2)
        s.verify(s.enumerate_plans(4), w, s.optimize(w, 4))

    def test_forced(self):
        w = (1, 0, 0, 0)
        positive = s.Decision(s.Score(0, 0), "stop", 1, (), {})
        probe = s.Decision(s.Score(0, 0), "Z", 1, (positive, positive), {})
        self.assertEqual(s.force(w, 4, probe, 0), s.Score(96 * 256, 0))
        for t in (1, 2):
            self.assertEqual(s.force(w, 4, probe, t), s.Score(96 * 256, 256))
        self.assertEqual(s.force(w, 4, probe, 3), s.Score(32 * 256, 256))

    def test_pooled(self):
        groups = {(8, 8): [(8, 0, 0, 8), (0, 8, 8, 0)]}
        summary = s.compare(groups, 8)
        self.assertEqual(summary["full"], summary["pooled"])
        self.assertEqual(summary["fullChecks"], 0)
        self.assertEqual(summary["fullFirst"], {"stop": 2})


if __name__ == "__main__":
    unittest.main()
