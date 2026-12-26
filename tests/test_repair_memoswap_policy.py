import unittest

import numpy as np
import rtm_repair_memoswap_policy as p
import rtm_repair_memoswap_verify as verify


class AssignmentTest(unittest.TestCase):
    def test_gates(self):
        rng = np.random.default_rng(7472)
        d = {"runs": np.tile(["(1,)", "1", "2"], (8, 3, 1))}
        z = {
            "hidden": rng.normal(size=(2, 32, 4, 2, 2, 2)),
            "char": rng.normal(size=(4, 2, 2)),
            "qwenWeight": np.ones(8),
            "gemmaWeight": np.ones(8),
        }
        raw = [
            {"h": rng.normal(size=(512, 8)), "ask": rng.normal(size=(4, 2, 2, 2, 2))}
            for _ in range(2)
        ]
        g = p.gates(d, z, raw)
        np.testing.assert_array_equal(g["gates"], verify.decisions(z, raw)["gates"])

    def test_choices(self):
        a = np.tile([[1.0, 2.0], [2.0, 1.0]], (3, 256, 1))
        a[1] *= -1
        fixed = np.tile([-1.0, 1.0], (8, 1))
        gates = np.broadcast_to([True, False], (*p.SHAPE, 2))
        x = p.choices(a, fixed, gates)
        self.assertEqual(x.shape, (8, 4, 2, 2, 2, 2, 2, 3))
        self.assertTrue((x[..., 1, :2] == -1).all())
        self.assertTrue((x[..., 0, 0] == [1, -1]).all())
        self.assertTrue((x[..., 0, 1] == [-1, 1]).all())
        self.assertTrue((x[..., 1, 2] == np.array([1, -1])[:, None, None]).all())

    def test_tokens(self):
        o = {"tokens": np.full(4096, 2), "neutral": np.tile([1, 2], (4096, 1))}
        r = {
            "tokens": np.full(1056, 2),
            "neutral": np.repeat([[1, 2], [2, 1]], 512, axis=0),
            "replayError": np.zeros(512),
        }
        p.match(o, r)
        r["neutral"][512] = [1, 2]
        with self.assertRaises(ValueError):
            p.match(o, r)
