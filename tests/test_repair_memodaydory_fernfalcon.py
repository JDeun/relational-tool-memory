import unittest

import numpy as np
import rtm_repair_memodaydory_fernfalcon as t


class Blind(unittest.TestCase):
    def test_codes(self):
        rng = np.random.default_rng(330)
        for env in t.TEST:
            data, key = t.scene(rng, env)
            n, target, obs, choices, _reports = data
            self.assertEqual(len({*target, *choices, *obs}), 2 * n + 8)
            self.assertEqual(len(t.library(n)[0]), len(t.s.hypotheses(n)))
            arms = t.direct(data, env)
            for z in arms.values():
                np.testing.assert_allclose(z.sum((1, 2)), 1.0)
                np.testing.assert_allclose(z.sum(1), np.tile(z[0].sum(0), (6, 1)))
            out = t.assess(arms, key)
            np.testing.assert_allclose(out["mix"][:, 0], out["random"][:, 3])

    def test_oracle(self):
        data, _key = t.scene(np.random.default_rng(460), t.TEST[0])
        z = t.direct(data)["mix"]
        for k in range(6):
            gains = t.utility(z).sum(2)[:, k]
            score = sum(
                z[k, y, a] * t.grade(z, [k, k], (a, np.full(6, y), 0))[:, 0]
                for y in range(2)
                for a in range(4)
            )
            np.testing.assert_allclose(gains, score)
