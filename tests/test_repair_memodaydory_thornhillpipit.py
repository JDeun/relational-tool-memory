import unittest

import rtm_repair_memodaydory_thornhillpipit as r


class Joint(unittest.TestCase):
    def test_width(self):
        self.assertEqual(sum(int(r.np.prod(v)) for v in r.SHAPES), 224)

    def test_paired(self):
        seed = 290566001
        w, _ = r.f.develop(seed + 30000, 1)
        coef = r.m.fit(seed + 50000, 1)[1]
        heads, y = r.learn(seed + 60000, coef, 1)
        self.assertEqual(len(y), 40)
        model = r.b.reader(seed + 40000, w, 1)
        result = r.run(
            seed, 4, "again", True, coef, heads, (w, model, r.lut.catalog(w))
        )
        self.assertEqual(len(result["checks"]), 5)
        self.assertEqual(result["scores"]["direct"], result["scores"]["memory"])
