import unittest

import rtm_repair_memodaydory_snapper as s


class Checks(unittest.TestCase):
    def test_cluster(self):
        a = s.paired([1.0, -2.0, 0.0, 3.0])
        self.assertEqual((a["wins"], a["ties"], a["min_leave"]), (2, 1, -1))

    def test_negative(self):
        self.assertEqual(s.paired([-1.0, -2.0])["min_leave"], -2.0)

    def test_independent(self):
        a = [
            seed + offset
            for seed in s.SEEDS
            for offset in (0, 10, 20, 70, 30, 40, 80, 60, 100, 110, 200, 210, 300, 310)
        ]
        self.assertEqual(len(set(a)), len(a))

    def test_mixture(self):
        self.assertEqual([s.TEST["mixed"].count(r) for r in s.m.TRAIN], [3, 2])

    def test_always(self):
        t = s.t
        import torch

        env = t.World(931211, 4, 5, (0.17,), s.m.R)
        q = t.play(
            env,
            None,
            None,
            torch.tensor([0.11, 0.33], dtype=t.DT),
            0.6,
            s.m.COST,
            None,
            "always",
        )
        self.assertTrue(q.take.all())
        self.assertTrue((q.logit > 0).all())
