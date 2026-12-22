import unittest

import numpy as np
import rtm_repair_memoselect_policy as p


def panel():
    rng = np.random.default_rng(7566)
    d = p.src.sources()
    d.update(
        display=p.src.ROWS,
        slope=np.ones((2, 2)),
        runs=np.tile(["x", "a", "b"], (32, 3, 1)),
        testPhi=rng.normal(size=(32, 3, 2, 8)),
    )
    i, l, m, k, s, _ = p.src.ROWS.T
    mask = (l == i % 2) & (m == k) & (m == (i // 2) % 2) & (s == (i // 4) % 2)
    idx = d["liveRows"] = np.flatnonzero(mask)
    world = d["liveWorld"] = (i[mask] // 8) % 2
    raw = []
    for _ in range(2):
        x = rng.normal(size=(7, 7, 2, 1024, 2))
        x[3] = x[0]
        x[5] = x[0, :, ::-1]
        x[4] = x[1, :, ::-1]
        off = rng.normal(size=(1024, 2))
        row = {
            "logits": x,
            "off": off,
            "native": off.copy(),
            "weights": np.ones((7, 4, 2, 1024, 3)) / 3,
            "channels": np.zeros((2, 7, 1024, 3, 4)),
            "name": rng.normal(size=(32, 2, 2, 2, 2)),
            "parameters": np.full(4, 320),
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
        row.update(
            trainMean=np.ones((4, 3)) / 3,
            audited=np.stack([x[:, :4]] * 2),
            auditWeights=np.full((2, 7, 4, 2, 1024, 3), 1 / 3),
            liveNorm=np.repeat([[0], [1]], 64, axis=1),
            liveLogits=np.stack([off[idx], x[0, 0, world, idx]]),
            liveError=np.zeros((2, 64, 2)),
        )
        raw.append(row)
    return d, raw


class PredictionsTest(unittest.TestCase):
    def test_observations(self):
        d, x = panel()
        z = p.policy(d, x)
        self.assertEqual(z["paths"].shape, (2, 32, 2, 2, 2, 2, 2, 7, 10))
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
        x[0]["weights"][1, 0, 0, 0, 0] = -1
        with self.assertRaises(ValueError):
            p.policy(d, x)

    def test_live(self):
        d, x = panel()
        x[0]["liveError"][1, 0, 0] = 0.01
        with self.assertRaises(AssertionError):
            p.policy(d, x)
        x[0]["liveLogits"][1, 0, 0] += 0.01
        with self.assertRaises((AssertionError, ValueError)):
            p.policy(d, x)
