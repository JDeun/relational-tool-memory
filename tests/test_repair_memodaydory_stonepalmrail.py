import unittest

import rtm_repair_memodaydory_stonepalmrail as r


class MatchedChecks(unittest.TestCase):
    def test_one_likelihood(self):
        p = r.np.array([0.8, 0.1, 0.05, 0.05])
        t = p[::-1]
        rows = [(0, 0, 0, {"retain": p, "invert": t, "memory": p}) for _ in range(4)]
        r.skip(rows, [0.6, 0.9, 0.9, 0.9, 0.9], 0)
        for row in rows:
            r.np.testing.assert_allclose(row[3]["skip"], 0.6 * p + 0.4 * t)

    def test_pair(self):
        seed = 292366001
        coef = r.m.fit(seed + 50000, 1)[1]
        z = r.run(seed, 3, "again", True, coef, False)
        self.assertEqual(z["now"]["scores"]["other"][3], 1)
        self.assertEqual(z["future"]["scores"]["other"][3], 0)
        self.assertEqual(z["trust"][0][:2], z["trust"][2][:2])
