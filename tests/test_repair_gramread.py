import unittest

import numpy as np
from rtm_repair_gramread_cache import reduce_head
from rtm_repair_gramread_policy import channel, read
from rtm_repair_gramread_verify import direct, expected


class CompressedReadTest(unittest.TestCase):
    def test_dense_cases(self):
        rng = np.random.default_rng(687601)
        for cap in (0, 7.5, 30):
            for d in (1, 5, 76):
                h = rng.normal(size=(9, d))
                h[0] = 0
                head = rng.normal(size=(2, d))
                if cap == 7.5:
                    head[1] = head[0]
                gain = rng.normal(size=d)
                bias = rng.normal(size=2)
                eps = 1e-5
                rows, common = reduce_head(h, head, gain, bias, eps, cap)
                self.assertEqual(rows.shape, (9, 3))
                self.assertEqual(common.size, 8)
                memory = rng.normal(size=(2, 4, 3, 5, 2, 4))
                t = rng.normal(size=42)
                idx = rng.integers(9, size=(2, 4, 5))
                aligned = np.broadcast_to(
                    rows[idx][:, :, None, :, None, :], (*memory.shape[:-1], 3)
                )
                z = read(aligned, common, channel(t, memory))
                live = direct(
                    {
                        "hidden": h,
                        "head": head,
                        "gain": gain,
                        "bias": bias,
                        "eps": eps,
                        "cap": cap,
                    },
                    idx,
                    memory,
                    t,
                )
                np.testing.assert_allclose(z, live, atol=1e-10, rtol=0)

    def test_no_direction_and_empty_write(self):
        h = np.ones((3, 4))
        with self.assertRaises(ValueError):
            reduce_head(h, np.zeros((2, 4)), np.ones(4), np.zeros(2), 1e-6, 1.0)
        row, c = reduce_head(h, np.ones((2, 4)), np.ones(4), np.zeros(2), 1e-6, 0)
        np.testing.assert_array_equal(read(row, c, np.zeros((3, 2))), 0)
        c[2] = 0.0
        with self.assertRaises(ValueError):
            read(row, c, np.zeros((3, 2)))

    def test_mixture(self):
        f = np.broadcast_to([0.5, 0, 0, 0.5], (2, 3, 8, 4))
        p = np.array([0.1, 0.5, 0.9])
        law = {"law": f, "risk": np.broadcast_to(p, (2, 3, 3))}
        action = np.broadcast_to([0, 1], (2, 3, 3, 2, 8, 2))
        probe = np.zeros((2, 2, 3, 8), int)
        probe[1] = 1
        scores = expected(action, probe, law)
        for i in range(3):
            np.testing.assert_allclose(scores[:, :, i], 1 - p[i])
