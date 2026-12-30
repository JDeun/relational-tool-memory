import unittest

import rtm_repair_memodaydory_snowfirchat as r


class Regime(unittest.TestCase):
    def test_boundary(self):
        law, prior = r.b.estimate(r.a.train(249166001)[1])
        f = r.Filter(law, prior)
        for j in range(25):
            self.assertEqual(f.w, r.unfold(prior, f.rows))
            self.assertEqual(sum(r.unfold(prior, [[1] * 20] * j)), 234 * sum(prior))
            f.observe(((0, j % 2), (1, j // 2 % 2)))
        f.audit(7, lambda s: s.w)

    def test_paths(self):
        seed = 249166001
        counts = r.a.train(seed)
        for k in [0, 3, 4, 7]:
            row = r.fixed(seed, k, counts)
            self.assertEqual(row["early"]["n"], 4)
            self.assertEqual(row["diag"]["revision"], 3)
            self.assertEqual(
                row["post"]["scores"]["direct"], row["post"]["scores"]["memory"]
            )

    def test_identification(self):
        for c, d, p, want in [
            (0.15, 0.05, 2 / 15, 0.54),
            (0.65, 0.15, 0.45, 0.5 + 4 * 0.65 / 15),
        ]:

            def q(D, p=p):
                return r.np.array([1 - p - D / 2, D / 2, D / 2, p - D / 2])

            low, high = q(d / 3), q(d / 3 + c)
            risks = []
            for x in r.b.GROUPS:
                old = r.a.BITS[x]
                scores = []
                for i, j in r.b.combinations(range(6), 2):
                    keep = high if old[i] != old[j] else low
                    change = (
                        sum(
                            high if r.a.BITS[y, i] != r.a.BITS[y, j] else low
                            for y in r.b.GROUPS
                            if y != x
                        )
                        / 9
                    )
                    scores.append(r.np.maximum(keep, change).sum() / 2)
                risks.append(sum(scores) / 15)
            r.np.testing.assert_allclose(risks, want)
