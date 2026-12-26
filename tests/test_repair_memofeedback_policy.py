import unittest

import numpy as np
import rtm_repair_memofeedback_policy as p


def panel():
    rng = np.random.default_rng(7536)
    d = p.src.sources()
    d.update(
        display=p.src.ROWS,
        slope=np.ones((2, 2)),
        runs=np.tile(["x", "a", "b"], (32, 3, 1)),
        testPhi=rng.normal(size=(32, 3, 2, 8)),
    )
    raw = []
    for _ in range(2):
        x = rng.normal(size=(7, 6, 2, 1024, 2))
        x[3] = x[0]
        x[5] = x[0, :, ::-1]
        x[4] = x[1, :, ::-1]
        off = rng.normal(size=(1024, 2))
        row = {
            "logits": x,
            "off": off,
            "native": off.copy(),
            "scale": np.ones((7, 4, 2, 1024, 2)),
            "channels": np.zeros((2, 7, 1024, 4)),
            "name": rng.normal(size=(32, 2, 2, 2, 2)),
            "parameters": np.ones(4),
            "identical": np.zeros((2, 4)),
        }
        for k in (
            "trainError",
            "replayError",
            "ordinaryFirst",
            "ordinaryLast",
            "ordinaryError",
        ):
            row[k] = np.zeros(24)
        raw.append(row)
    return d, raw


class PredictionsTest(unittest.TestCase):
    def test_observations(self):
        d, x = panel()
        z = p.policy(d, x)
        self.assertEqual(z["paths"].shape, (2, 32, 2, 2, 2, 2, 2, 7, 9))
        np.testing.assert_array_equal(z["votes"][..., 0, :], z["votes"][..., 3, :])
        x[1]["logits"][3, 0, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            p.policy(d, x)

    def test_copy(self):
        d, x = panel()
        d["slope"][:] = 0
        z = p.policy(d, x)
        self.assertFalse(z["use"].any())
        self.assertTrue((z["votes"][..., 0, :, :, :] == 1).all())
        self.assertTrue((z["votes"][..., 1, :, :, :] == -1).all())

    def test_reject(self):
        d, x = panel()
        x[0]["scale"][1, 0, 0, 0, 0] = -1
        with self.assertRaises(ValueError):
            p.policy(d, x)
