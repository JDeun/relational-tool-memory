import unittest

import rtm_repair_memodaydory_nightglenrail as r


class Pair(unittest.TestCase):
    def test_history(self):
        seed = 300566001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, _ = r.train(seed + 60000, coef, 1)
        z = r.run(
            seed,
            3,
            "return",
            True,
            coef,
            r.damage(seed, 3, 3),
            models,
            r.fold(models["memory"]),
        )
        self.assertEqual(z["matched"][1][0], 38 * int(z["eligible"]))

    def test_signs(self):
        self.assertTrue(
            r.same_prior(r.np.arange(40).reshape(2, 10, 2), r.np.arange(40))
        )
        self.assertFalse(
            r.same_prior(r.np.arange(40).reshape(2, 10, 2), r.np.arange(40)[::-1])
        )
        for a in ([0, 1], [0, 0, 1, 1], [0], [1, 0, 0]):
            self.assertEqual(r.d.match(a), r.d.match([1 - z for z in a]))
