import unittest

import rtm_repair_memodaydory_icefieldlark as s


class Shared(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = s.a.c.fit(182356001)

    def test_view(self):
        for k in range(8):
            row = s.trial(182356101 + k, k, self.trained, 0.27, 64)
            self.assertEqual(row["info"]["drift"], [0] * 4)

    def test_budget(self):
        cap, _z, spent = s.fit(182356001, self.trained, 32)
        self.assertLessEqual(spent, cap + 1e-8)

    def test_position(self):
        task = s.job(182356211, 3, 48)
        w, u, _p, _r, q = s.start(task, self.trained)
        episode = task._episode
        q0 = s.t.full(
            w,
            u,
            (episode.inv, episode.log, task.size),
            self.trained[1],
            self.trained[0],
        )
        s.np.testing.assert_array_equal(q, q0)
