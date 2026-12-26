"""Portable format and accounting checks with handmade SCULL inputs."""

import unittest

import numpy as np
import rtm_repair_memodaydory_scull as m


class Scull(unittest.TestCase):
    def setUp(self):
        self.x = (
            np.eye(64)[0],
            np.zeros((64, 3, 64)),
            np.zeros((64, 3, 32)),
            np.eye(64),
            np.zeros((64, 32)),
        )
        self.x[1][:, :, 1] = 1.0
        self.x[3][7] = self.x[0]
        self.x[4][:, 0] = 1.0

    def test_interleaved_layout_and_read_point(self):
        self.x[2][0, 2, 5] = -0.5
        words = np.frombuffer(m.record(self.x, 8), dtype="<f8")
        self.assertEqual(len(words), 18592)
        self.assertEqual(words[64], 1.0)
        self.assertEqual(words[128], 1.0)
        self.assertEqual(words[160 + 96 + 1], 1.0)
        self.assertEqual(words[160 + 2 * 96 + 64 + 5], -0.5)
        self.assertNotEqual(m.record(self.x, 8), m.record(self.x, 64))
        with self.assertRaises(ValueError):
            m.record(self.x, 2)

    def test_exact_nonzero_and_tie(self):
        positive = m.oracle(self.x, 8)
        self.assertEqual(positive["total"][:2], (1, 0))
        self.assertEqual(positive["effect"][:2], (1, 0))
        self.x[4][7] *= -1.0
        self.assertEqual(m.oracle(self.x, 8)["effect"][:2], (-1, 0))
        self.x[3][7] = self.x[1][0, 0]
        self.assertEqual(m.oracle(self.x, 8)["effect"][:2], (0, 1))

    def test_resource_accounting(self):
        sample = {
            "mode": "oar-effect",
            "tokens": 64,
            "totalNs": 640000,
            "batchNs": list(range(1, 81)),
            "signs": [1] * 128,
            "fallback": [0] * 128,
            "stateBytes": 16384,
            "sketchBytes": 1048,
            "startPeakBytes": 32768,
            "peakBytes": 49152,
            "addedPeakBytes": 16384,
            "pageBytes": 16384,
        }
        row = m.validate(sample, "oar-effect", 64)
        self.assertEqual(m.metrics(row)["usPerCorrect"], 1)
        self.assertEqual(m.metrics(row)["batchP95Ms"], 76e-6)
        for bad in (
            {"addedPeakBytes": 0},
            {"totalNs": 1},
            {"signs": [1]},
            {"sketchBytes": 0},
            {"fallback": [2] * 128},
        ):
            with self.assertRaises(ValueError):
                m.validate(dict(sample, **bad), "oar-effect", 64)
        with self.assertRaises(ValueError):
            m.summarize({"runs": [dict(sample, repeat=1)]})
