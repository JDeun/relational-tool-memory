import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_switch_contrast as calc
    import rtm_repair_memodaydory_switch_direction as grade


@unittest.skipIf(torch is None, "requires torch")
class Directions(unittest.TestCase):
    def setUp(self):
        self.w = np.array([[1.0, 2.0, 3.0]])
        scores = np.ones((1, len(calc.job.route.ARMS), 2), float)
        for name, change in (
            ("positive", [0.25, -0.75]),
            ("common", [0.5, 2.0]),
            ("commonZero", [0.75, 1.0]),
            ("reverse", [-0.25, 0.5]),
        ):
            scores[0, calc.job.route.ARMS.index(name)] += change
        self.z = {"scores": scores}
        for layer in (6, 12, 13):
            shape = (1, 2, 3, 3) if layer == 6 else (1, 2, 3)
            self.z["positive_h" + str(layer)] = np.ones(shape, np.float32)
            self.z["zero_h" + str(layer)] = np.zeros(shape, np.float32)

    def test_signs(self):
        a = calc.contrast(self.z, self.w)
        for name, want in (
            ("positive", [0.25, -0.75]),
            ("symmetric", [0.5, -1.25]),
            ("common", [-0.25, 1.0]),
            ("layer12", [6, 6]),
        ):
            np.testing.assert_array_equal(a[0, calc.DIRECTIONS.index(name)], want)
        d = grade.diagnose(a)
        self.assertEqual(d["fragile"], 2)
        self.assertEqual(d["marginReached"], 0)

    def test_isolation(self):
        a = calc.contrast(self.z, self.w)
        self.z["scores"][:, :, 0] *= -1
        self.z["positive_h6"][:, :, :2] *= -3
        b = calc.contrast(self.z, self.w)
        np.testing.assert_array_equal(a[:, :, 1], b[:, :, 1])
        np.testing.assert_array_equal(
            a[:, calc.DIRECTIONS.index("layer6")], b[:, calc.DIRECTIONS.index("layer6")]
        )

    def test_readout_shape(self):
        with self.assertRaises(ValueError):
            calc.contrast(self.z, self.w.astype(np.float32))
        self.z["scores"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            calc.contrast(self.z, self.w)

    def test_diagnostic_threshold(self):
        a = np.ones((1, len(calc.DIRECTIONS), 4), float)
        a[0, 0, :] = [-0.9, -1, -1.1, 0]
        report = grade.diagnose(a)
        self.assertEqual(report["marginReached"], 2)
        self.assertEqual(report["zeroEffects"], 1)
        a[:, 1] = 0
        with self.assertRaises(ValueError):
            grade.diagnose(a)

    def test_group_guard(self):
        y = np.ones((8, 6, 2), bool)
        a = np.broadcast_to(y[:, :, None, :], (8, 6, 2, 2)).copy()
        b = a.copy()
        b[0] = False
        panel = {"positive": a, "zero": b, "folded": a, "reverse": ~a}
        m = grade.counts(panel, y)
        self.assertFalse(m["directionalGain"])
        self.assertTrue(m["sameAsFolded"])
        b[1] = False
        self.assertTrue(grade.counts(panel, y)["directionalGain"])
