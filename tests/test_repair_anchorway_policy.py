import unittest

import numpy as np
import rtm_repair_anchorway_policy as src


class Calibration(unittest.TestCase):
    def test_correct_hidden_and_context_read(self):
        wanted = np.arange(64) % 2
        y = src.read.targets(wanted).astype(float)
        roles = y[:, 2]
        placeholder = y.copy()
        placeholder[:, :2] = 0
        run = {"routeLogits": np.zeros((64, 2, 2))}
        for key, features, step in (
            ("add", y, 1),
            ("off", placeholder, 4),
            ("blank", placeholder, 8),
        ):
            run[key + "Plane"] = features[::step, :2]
            run[key + "Hidden"] = features[::step]
        run["routeLogits"][:, :, 0] = roles[::8].reshape(64, 2)
        params = (np.zeros(3), 1, np.eye(3))
        routes = np.full((64, 2), "A. first\nB. second\nRequest: first")
        score, bits, r = src.predictions(run, params, routes)
        for idx in (0, 1, 2, 4, 8, 9, 10, 11):
            np.testing.assert_array_equal(score[idx], score[8])
            for k in range(3):
                np.testing.assert_array_equal(bits[idx, k], y[:, :2])
                np.testing.assert_array_equal(r[idx, k], roles)
        np.testing.assert_array_equal(score[5, 0], score[0, 2])
        np.testing.assert_array_equal(score[6, 2], score[0, 1])
        np.testing.assert_array_equal(bits[3], 0)
        self.assertFalse(np.array_equal(score[0, 0], score[0, 2]))
        rows = np.arange(64) * 16 + np.arange(64) % 8
        selected = np.column_stack([rows, rows ^ 14]).ravel()
        ids = np.stack([selected, selected ^ 1, selected])
        run.update(
            physicalState=src.read.layer.rows(64)[ids],
            physicalPlane=y[ids, :2],
            physicalHidden=y[ids],
            ordinaryError=np.zeros(6),
            ordinaryFirst=np.zeros(6),
            ordinaryLast=np.zeros(6),
        )
        check, _ = src.physical(run, params, score)
        self.assertGreater(check[6], 0)
        np.testing.assert_array_equal(np.delete(check, 6), 0)

    def test_response_mean_reversal(self):
        # Displayed A is strong. Ask for B with a negative signal.
        x = np.array([1.0, -1.0])
        for h, target in [(-1, 0.5), (0, -1 / 6), (1, -5 / 6)]:
            self.assertAlmostEqual(src.judge(x, np.asarray(-1.0), 1, h), target)
