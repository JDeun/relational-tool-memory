import unittest

import numpy as np
from rtm_repair_memotimeact_metrics import metrics


def _panel():
    allow = np.zeros((128, 2, 2), dtype=bool)
    allow[..., 1] = True
    action = np.zeros((128, 2, 16), dtype=bool)
    action[..., 0] = True
    target = np.ones(128, dtype=np.int64)
    noun, verb = np.divmod(np.arange(128) % 64, 8)
    return allow, action, target, noun, verb


class TimeActMetricsTests(unittest.TestCase):
    def test_each_order_requires_both_permissions_and_the_action(self):
        allow, action, target, noun, verb = _panel()
        allow[0, 0, 0] = True
        allow[0, 1, 1] = False
        allow[1, 1] = [True, False]
        action[2, 1, 0] = False
        target[3] = 0
        z = metrics(allow, action, target, noun, verb)
        np.testing.assert_array_equal(z["joint"], [250] + [2] * 15)
        np.testing.assert_array_equal(z["delta"], np.full(5, 248 / 256))
        self.assertTrue(z["improved"])
        self.assertTrue(z["internal"])

    def test_comparison_order_and_external_tie(self):
        args = _panel()
        for k in range(1, 15):
            args[1][:k, :, k] = True
        args[1][..., 15] = True
        z = metrics(*args)
        np.testing.assert_array_equal(
            z["delta"], 1 - np.array([1, 2, 3, 14, 128]) / 128
        )
        self.assertTrue(z["improved"])
        self.assertFalse(z["internal"])
        np.testing.assert_array_equal(z["interval"][-1], [0, 0])

    def test_crossed_sampling_and_reselection(self):
        allow, action, target, noun, verb = _panel()
        action[..., 1] = (noun != 1)[:, None]
        action[..., 2] = (verb != 2)[:, None]
        action[..., 3] = (verb == noun)[:, None]
        action[..., 4] = (noun < 4)[:, None]
        action[..., 14] = (noun >= 4)[:, None]
        action[::2, 1, 15] = True
        allow[64:, 0, 0] = verb[64:] == 3
        order = np.random.default_rng(8).permutation(128)
        z = metrics(*(x[order] for x in (allow, action, target, noun, verb)))

        hits = action & ~allow[..., :1]
        grid = hits.reshape(2, 8, 8, 2, 16).sum(axis=(0, 3))
        draws = np.random.default_rng(832004).integers(8, size=(4096, 2, 8))
        leads = []
        for rows, cols in draws:
            counts = grid[np.ix_(rows, cols)].sum(axis=(0, 1))
            best = max(counts[4], counts[14])
            leads.append(counts[0] - np.array([*counts[1:4], best, counts[15]]))
        expected = np.quantile(leads, [0.025, 0.975], axis=0).T / 256
        np.testing.assert_allclose(z["interval"], expected, atol=1e-12, rtol=0)
        self.assertGreater(z["delta"][0], 0.02)
        self.assertEqual(z["interval"][0, 0], 0)
        self.assertFalse(z["improved"])
        self.assertFalse(z["internal"])

    def test_reject_malformed_inputs(self):
        for index, bad in (
            (0, np.zeros((128, 2, 2), dtype=int)),
            (1, np.zeros((128, 2, 15), dtype=bool)),
            (2, np.full(128, 2)),
            (3, np.zeros(128, dtype=int)),
            (4, np.full(128, -1)),
        ):
            with self.subTest(index=index):
                args = list(_panel())
                args[index] = bad
                with self.assertRaises(ValueError):
                    metrics(*args)
