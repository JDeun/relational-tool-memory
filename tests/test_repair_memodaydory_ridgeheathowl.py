import unittest

import numpy as np
import rtm_repair_memodaydory_ridgeheathowl as r


class Verify(unittest.TestCase):
    def test_value(self):
        self.assertAlmostEqual(r.value(np.full((2, 2), 0.25)), 0.0)
        self.assertAlmostEqual(r.value(0.5 * np.eye(2)), 0.5)
        self.assertAlmostEqual(r.value(np.array([[0.2, 0.2], [0.3, 0.3]])), 0.0)

    def test_sign(self):
        seed = 286966001
        w, _ = r.f.develop(seed + 30000, 1)
        models = r.fit(seed + 50000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        result = r.run(seed, 2, "return", True, w, m, r.lut.catalog(w), models)
        self.assertEqual(result["scores"]["memory"], result["scores"]["direct"])
        info = result["check"]
        self.assertTrue(6 <= info["tick"] <= 19)
        self.assertEqual(len(info["window"]), 4)
        self.assertAlmostEqual(
            result["partition_loss"]["instant"],
            result["partition_loss"][
                "memory" if info["best"] == info["high"] else "low"
            ],
        )
