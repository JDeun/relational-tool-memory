import unittest

import numpy as np
import rtm_repair_relaytest_policy as src


class ReadRelay(unittest.TestCase):
    def test_second_display_preserves_bits_and_reverses_role(self):
        y = src.read.targets(np.arange(64) % 2)
        p, r = src.two(y[:, :2], 4 + y[:, 2])
        np.testing.assert_array_equal(r, y[:, 2])
        np.testing.assert_array_equal(p, y[:, :2])
        with self.assertRaises(ValueError):
            src.two(y[:, :2], np.ones(1023))

    def test_intact_and_corrupt_against_known_request(self):
        side = np.arange(64) % 2
        y = src.read.targets(side)
        h = y.astype(float)
        off = h.copy()
        off[:, :2] = 0
        run = {}
        for mode, x, k in (
            ("project", h, 1),
            ("add", h, 1),
            ("off", off, 4),
            ("blank", off, 8),
        ):
            run[mode + "Plane"] = x[::k, :2]
            run[mode + "Hidden"] = x[::k]
        run["routeLogits"] = np.zeros((64, 2, 2))
        run["routeLogits"][:, :, 0] = h[::8, 2].reshape(64, 2)
        mean = np.array([[0.8, -5 / 6], [0.59, 0.1]])
        params = np.zeros(3), 1.0, np.eye(3)
        routes = np.full((64, 2), "A. test\nB. rest\nRequest: test")
        flat, bits, roles = src.choices(run, params, mean, routes)
        for i in (1, 2, 6, 7, 8, 9, 10):
            np.testing.assert_array_equal(flat[i], flat[0])
            np.testing.assert_array_equal(roles[i], y[:, 2])
        np.testing.assert_array_equal(bits[5], y[:, :2] * [1, -1])
        np.testing.assert_array_equal(bits[3:5], 0)
        idx = np.arange(64) * 16 + np.arange(64) % 8
        pair = np.column_stack([idx, idx ^ 12]).ravel()
        rows = np.stack((pair, pair ^ 1, pair))
        run.update(
            physicalState=src.read.layer.rows(64)[rows],
            physicalHidden=h[rows],
            physicalPlane=h[rows, :2],
            ordinaryFirst=np.ones(6),
            ordinaryLast=np.ones(6),
            ordinaryError=np.zeros(6),
        )
        checks, _ = src.physical(run, params, mean, flat)
        self.assertGreater(checks[6], 0)
        np.testing.assert_array_equal(np.delete(checks, 6), 0)
