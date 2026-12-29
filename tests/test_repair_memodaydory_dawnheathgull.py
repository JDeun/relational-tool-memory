import unittest

import rtm_repair_memodaydory_dawnheathgull as t


class Future(unittest.TestCase):
    def test_stochastic(self):
        for k in range(8):
            r, law = t.graph(182556001 + k, k)
            for v in (r, law):
                t.np.testing.assert_allclose(v.sum(1), 1)

    def test_pair(self):
        tr = t.a.c.fit(182556001)
        for k in range(8):
            self.assertEqual(
                t.trial(182556101 + k, k, tr, 64)["info"]["drift"][:2], [0, 0]
            )

    def test_reversal(self):
        v = t.np.array([[0.9, 0.1], [0.7, 0.3]])
        p = v @ t.np.array([[0.6, 0.4], [0.0, 1.0]])
        self.assertEqual(p.argmax(1).tolist(), [0, 1])
