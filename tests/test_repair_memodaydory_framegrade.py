"""Independent exact masses, perturbation gates and microbenchmark output checks."""

import unittest

import numpy as np
import rtm_repair_memodaydory_frame as fr
from rtm_repair_memodaydory_framecost import timing
from rtm_repair_memodaydory_framegrade import grade


class FrameRisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.epoch = fr.load_inputs()
        cls.raw = fr.freeze(cls.epoch)
        cls.result = grade(cls.raw, cls.epoch)

    def test_address_separation(self):
        gate = self.result["gates"]
        self.assertTrue(gate["primary"])
        self.assertTrue(gate["secondary"])
        self.assertFalse(gate["tiesDirect"])
        # The joint gain need not improve A alone.
        a = self.result["cleanAccuracy"]
        self.assertLess(a[5][0], a[2][0])
        self.assertGreater(a[5][1], a[2][1])

    def test_predictions_restored(self):
        c = np.array(self.result["counts"])
        self.assertEqual(self.result["evaluatedCells"], 1260)
        np.testing.assert_array_equal(c[:, :2], c[:, 2:])
        self.assertTrue(np.any(c[:, 0] != c[:, 1]))
        np.testing.assert_array_equal(c[0], c[2])

    def test_op_times(self):
        r = timing(8, 5)
        self.assertEqual(r["array_bytes_per_frame"], 32)
        self.assertEqual(r["result_bytes"], 256)
        self.assertTrue((np.array(r["raw_ns"]) > 0).all())
        for p in r["order"]:
            self.assertEqual(sorted(p), [0, 1])
