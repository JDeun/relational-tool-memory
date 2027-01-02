import unittest

import numpy as np
import rtm_repair_memodaydory_mapleportdove as r


class Folding(unittest.TestCase):
    def test_size(self):
        z = r.fold([np.zeros(v) for v in r.SHAPES])
        self.assertEqual(sum(w.size for w in z), 539)

    def test_run(self):
        seed = 299366001
        coef = r.m.fit(seed + 50000, 1)[1]
        w, _ = r.train(seed + 60000, coef, 1)
        obj = r.run(
            seed,
            3,
            "return",
            True,
            coef,
            r.damage(seed, 3, 3),
            {"memory": w},
            r.fold(w),
        )
        self.assertEqual(obj["scores"]["memory"], obj["scores"]["dense"])
