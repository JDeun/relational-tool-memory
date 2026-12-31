import unittest

import rtm_repair_memodaydory_ashmerepipit as r


class Cross(unittest.TestCase):
    def test_pattern(self):
        for i in range(16):
            self.assertEqual(
                i, r.code({k: [1, i >> j & 1] for j, k in enumerate(r.ORDER)})
            )

    def test_both(self):
        seed = 300166001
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
        for j, key in enumerate(r.ORDER):
            self.assertEqual(
                sum(x >> j & 1 for x in z["patterns"]), z["scores"][key][2]
            )
