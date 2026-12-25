import unittest

import numpy as np
from rtm_repair_memodaydory_grid_bayes import posterior

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_switch_fit import REVISIONS, fit, memory


@unittest.skipIf(torch is None, "requires torch")
class Memory(unittest.TestCase):
    def setUp(self):
        self.x = [0, 1, 2, 3, 5, 6]
        self.out = np.array([[1, 1], [0, 0], [1, 0], [0, 1], [1, 1], [0, 0]], bool)

    def test_all_stages_mask_both_settings(self):
        for i in range(6):
            other = self.out.copy()
            other[i] = ~other[i]
            for stage in REVISIONS:
                a = memory(self.x, self.out, i, stage)
                b = memory(self.x, other, i, stage)
                for key, value in a.items():
                    np.testing.assert_array_equal(value, b[key])
                self.assertFalse(a["coeff"][:, i].any())
                np.testing.assert_allclose(a["coeff"].sum(-1), 1, atol=1e-6)
                self.assertAlmostEqual(float(a["prob"].sum()), 1, places=6)

    def test_orphan_used_only_for_individual_inference(self):
        a = memory(self.x, self.out, 3, "withdrawn")
        self.assertTrue((a["coeff"][:, 0] == 0).all())
        self.assertEqual(a["pooled"][0], 0)
        pairs = [
            (x, s, self.out[i, s])
            for i, x in enumerate(self.x)
            if i != 3
            for s in (0, 1)
            if (i, s) != (0, 0)
        ]
        np.testing.assert_array_equal(a["mass"], posterior(pairs, 3)["mass"])
        self.assertFalse(np.array_equal(a["mass"], posterior(pairs[1:], 3)["mass"]))

    def test_missing_class_does_not_vote(self):
        a = memory(self.x, np.zeros_like(self.out), 4, "active")
        np.testing.assert_array_equal(a["coeff"][1], a["pooled"])
        np.testing.assert_array_equal(a["vote"], [[-1, 0], [-1, 0]])

    def test_all_held_states_excluded(self):
        rng = np.random.default_rng(20)
        h = rng.normal(size=(5, 8, 6, 2, 2, 9)).astype(np.float32)
        y = rng.integers(0, 2, (8, 6, 2), dtype=np.uint8).astype(bool)
        a = fit(h, y, 2, self.x)
        h[:, 2] = np.nan
        b = fit(h, y, 2, self.x)
        y[2] = ~y[2]
        c = fit(h, y, 2, self.x)
        for key, v in a.items():
            np.testing.assert_array_equal(v, b[key])
            if not key.startswith(REVISIONS):
                np.testing.assert_array_equal(v, c[key])
            if key.startswith("active_"):
                np.testing.assert_array_equal(v, a[key.replace("active_", "restored_")])

    def test_malformed(self):
        for stage in ("before", "edit", 0):
            with self.assertRaises(ValueError):
                memory(self.x, self.out, 1, stage)
