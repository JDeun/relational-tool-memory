import unittest

import rtm_repair_memodaydory_mountainlark as t


class Before(unittest.TestCase):
    def test_prediction(self):
        p = t.forecast(t.np.array([[0, 1, 1], [0, 1, 0], [1, 0, 0]]))
        t.np.testing.assert_allclose(p[:, 0], p[:, 1])
        self.assertAlmostEqual(p[0, 2, 0], 1 / 24)
        self.assertGreater(p[1, 2, 1], p[1, 0, 1])
        self.assertEqual(
            sum(t.run(t.np.random.default_rng(732), t.b.SPANS[-1], 6)["alarm"][3][:4]),
            6,
        )
