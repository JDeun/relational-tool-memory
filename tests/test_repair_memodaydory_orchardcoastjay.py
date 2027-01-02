import unittest

import numpy as np
import rtm_repair_memodaydory_orchardcoastjay as b


class Joint(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(len(b.GROUPS), 10)
        for flag in (0, 1):
            law, _ = b.estimate(b.a.train(248366001)[flag])
            single, group = law[0, 1], law[0, b.GROUPS[0]]
            for i, j in b.combinations(range(6), 2):
                prob = law @ (b.a.BITS[:, i] != b.a.BITS[:, j]).astype(int)
                expect = np.array(
                    [
                        2 * single + 2 * group * (b.a.BITS[n, i] != b.a.BITS[n, j])
                        for n in b.GROUPS
                    ]
                )
                np.testing.assert_array_equal(prob, expect)

    def test_all(self):
        seed = 248366001
        counts = b.a.train(seed)
        for k in range(8):
            r = b.stream(seed, k, counts, 7)
            self.assertEqual(r["diag"]["revision"], 1)
            self.assertEqual(r["scores"]["direct"], r["scores"]["memory"])

    def test_independent(self):
        law, prior = b.estimate(b.a.train(248366001)[0])
        v = b.posterior(prior, [((0, 1), (1, 0))], law)
        self.assertTrue(all(v[i] * prior[0] == v[0] * prior[i] for i in range(10)))
