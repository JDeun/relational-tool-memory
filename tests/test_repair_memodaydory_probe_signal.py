"""Pure synthetic checks for the paired conditional write."""

import unittest

import numpy as np
from rtm_repair_memodaydory_probe_signal import propose


class ProbeSignal(unittest.TestCase):
    def setUp(self):
        self.early = np.tile(np.array([[0, 1, 0]], np.float32), (8, 1))
        self.source = np.tile(np.array([[3, 4, 0], [-6, 8, 0]], np.float32), (4, 1))
        self.hist = np.array(
            [
                [[1, 1], [1, 1]],
                [[1, -1], [1, -1]],
                [[1, 1], [1, -1]],
                [[-1, -1], [1, 1]],
            ],
            np.int8,
        )
        self.params = {
            "individual": np.array([[0, 1, 0], [1, 0, 0], [2, 0, 1], [0, 0, 0]], float),
            "relation": np.zeros((4, 6)),
            "common": np.zeros((4, 3)),
            "difference": np.zeros((4, 3)),
            "scales": np.ones((4, 2)),
        }
        self.params["relation"][1, 0] = 1

    def test_means_conflict_and_half_trust(self):
        h = propose(self.early, self.source, self.hist, self.params)
        np.testing.assert_allclose(h["q"], 1.2 / np.hypot(1.2, 1))
        u = 0.5 * (1 / np.sqrt(2) + np.tile([0.6, -0.6], 4) / np.hypot(0.6, 1))
        np.testing.assert_allclose(h["u"], u)
        np.testing.assert_array_equal(h["a"], [1, 1, 1, -1, 1, 0, 0, 0])
        np.testing.assert_array_equal(h["c"], [1, -1, 0, 1])
        np.testing.assert_array_equal(h["trust"], [1, 0, 0.5, 1])
        self.assertEqual(h["delta"].dtype, np.float32)
        for k, v in h.items():
            if k != "delta":
                self.assertEqual(v.dtype, np.float64)
        for i in range(8):
            j, b = i ^ 1, i // 2
            m = (1 - abs(u[i])) * h["trust"][b] * h["q"][b] * (u[j] + h["a"][j]) / 2
            self.assertAlmostEqual(h["message"][i], m)
            np.testing.assert_allclose(h["delta"][i], [0, 0, 0.25 * m], atol=1e-8)
        self.params["relation"] *= -1
        reverse = propose(self.early, self.source, self.hist, self.params)
        np.testing.assert_array_equal(reverse["trust"], [0, 1, 0.5, 0])
        np.testing.assert_allclose(reverse["message"][4:6], -h["message"][4:6])

    def test_exchange(self):
        original = propose(self.early, self.source, self.hist, self.params)
        order = np.arange(8) ^ 1
        swapped = propose(
            self.early[order], self.source[order], self.hist[:, :, ::-1], self.params
        )
        for key, v in original.items():
            expected = v[order] if key in ("u", "a", "message", "delta") else v
            np.testing.assert_array_equal(swapped[key], expected)

    def test_withdraw_reapply_and_cancel(self):
        full = propose(self.early, self.source, self.hist, self.params)
        single = propose(self.early, self.source, self.hist[:, :1], self.params)
        np.testing.assert_array_equal(single["trust"], [1, 0, 1, 1])
        np.testing.assert_array_equal(single["a"], self.hist[:, 0].ravel())
        empty = propose(self.early, self.source, self.hist[:, :0], self.params)
        for key in ("a", "c", "trust", "message", "delta"):
            self.assertFalse(empty[key].any())
        again = propose(self.early, self.source, self.hist, self.params)
        self.assertEqual(full["delta"].tobytes(), again["delta"].tobytes())
        self.params["scales"][:, 0] = 0
        cancellation = propose(self.early, self.source, self.hist, self.params)
        self.assertFalse(cancellation["message"][6:].any())
        self.params["scales"][:] = 0
        self.assertFalse(
            propose(self.early, self.source, self.hist, self.params)["delta"].any()
        )

    def test_projection_cap_and_sign(self):
        rng = np.random.default_rng(987101)
        d = 17
        x, y = rng.standard_normal((2, 8, d)).astype(np.float32)
        params = {
            k: rng.standard_normal((4, d))
            for k in ("individual", "common", "difference")
        }
        params.update(relation=rng.standard_normal((4, 2 * d)), scales=np.ones((4, 2)))
        h = propose(x, y, self.hist, params)
        w = params["individual"][1]
        self.assertAlmostEqual(w @ h["direction"], 0.0)
        self.assertAlmostEqual(np.linalg.norm(h["direction"]), 1.0)
        self.assertGreater(np.linalg.norm(h["delta"]), 0.0)
        norm = np.linalg.norm(y.astype(float), axis=1)
        cap = 0.05 * norm.reshape(4, 2).min(axis=1).repeat(2)
        self.assertTrue((np.linalg.norm(h["delta"], axis=1) <= cap).all())
        np.testing.assert_array_equal((y + h["delta"]) @ w > 0, y @ w > 0)

    def test_parallel_and_zero(self):
        for eps in (0.0, 1e-15):
            self.params["individual"][2] = [1, eps, 0]
            h = propose(self.early, self.source, self.hist, self.params)
            self.assertFalse(h["direction"].any())
            self.assertFalse(h["delta"].any())
        self.params["individual"][2] = [0, 1, 0]
        self.source[0] = 0
        h = propose(self.early, self.source, self.hist, self.params)
        self.assertFalse(h["delta"][:2].any())

    def test_reject_bad_inputs(self):
        for hist in (self.hist.astype(float), self.hist[:2], self.hist * 0):
            with self.assertRaises(ValueError):
                propose(self.early, self.source, hist, self.params)
        self.params["scales"][2, 1] = -1
        with self.assertRaises(ValueError):
            propose(self.early, self.source, self.hist, self.params)
