import unittest

import rtm_repair_memodaydory_oakvalleytern as t


class Learn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = t.a.c.fit(183956001)
        cls.net = t.train(183956001, cls.model, 64)
        cls.prior = t.d.train(183956001, cls.model, 64)

    def test_regret(self):
        p = t.np.array([[4.0, 1.0], [2.0, 3.0]])
        t.np.testing.assert_allclose(t.regret(p, p[:, ::-1]), [0.6, 0.2])

    def test_width(self):
        self.assertEqual(self.net[0].shape, (21, 32))
        self.assertEqual(self.net[1].shape, (53,))

    def test_count(self):
        for k in range(8):
            row = t.m.trial(
                183956101 + k, k, self.model, 64, t.plans(self.net, self.prior)
            )
            self.assertEqual(row["info"]["risk"][3], row["info"]["typeonly"][3])
