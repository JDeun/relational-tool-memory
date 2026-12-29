import unittest

import rtm_repair_memodaydory_dawnvalleytern as i


class Paired(unittest.TestCase):
    def test_uniform(self):
        w = i.d.Joint(169756001, 5, 64).observe()
        v = i.choose(169756001, w)
        self.assertEqual(set(v), {0, 1, 2})

    def test_stop(self):
        w = i.d.Joint(169756002, 0, 20).observe()
        self.assertTrue((i.choose(169756002, w) == 3).all())

    def test_same(self):
        p, s, _ = i.e.train(169756003)
        for k in range(8):
            out = i.trial(169756020 + k, k, p, s, 64)
            self.assertEqual(out["info"]["difference"][-1], 0)
