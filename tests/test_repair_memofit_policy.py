import unittest

import numpy as np
import rtm_repair_memofit_policy as p
from test_repair_memoselect_policy import panel as original


def panel():
    d, raw = original()
    d["runs"] = np.concatenate(
        [p.rerun(), np.tile(["x", "a", "b"], (32, 1, 1))], axis=1
    )
    for r in raw:
        x = r["logits"] = np.repeat(r["logits"][:, None], 3, axis=1)
        x[:, :, 4] = x[:, :, 0]
        x[:, 1:, 0] *= -1
        r.update(
            liveNorm=np.repeat([[0], [1], [1], [1], [1], [1]], 64, axis=1),
            liveError=np.zeros((6, 64, 2)),
            midError=np.zeros((7, 4, 2, 1024)),
        )
        r["liveLogits"] = np.stack(
            [
                r["off"][d["liveRows"]],
                *[x[0, s, 0, d["liveWorld"], d["liveRows"]] for s in range(3)],
                *[x[t, 0, 0, d["liveWorld"], d["liveRows"]] for t in (6, 2)],
            ]
        )
    return d, raw


class FitTest(unittest.TestCase):
    def test_ratio(self):
        values = np.ones((32, 2, 2))
        values[:, 0] = 2
        gate, w = p.select(values)
        np.testing.assert_array_equal(gate[..., 2], gate[..., 1])
        self.assertTrue((w == 1).all())
        values[:, 0] *= 1.01
        self.assertTrue((p.select(values)[0][..., 2] == 3).all())
        values[:, 0] *= -1
        g, _ = p.select(values)
        np.testing.assert_array_equal(g, p.select(abs(values))[0])

    def test_actions(self):
        d, raw = panel()
        z = p.policy(d, raw)
        self.assertEqual(z["routed"].shape, (2, 32, 16, 2, 2, 5, 2))
        self.assertEqual(z["actions"].shape, (2, 32, 8, 2, 2, 5, 6))
        self.assertEqual(z["gate"].shape, (81, 32, 2, 2, 3))
        x = z["actions"]
        np.testing.assert_array_equal(x[..., 0, 3, :], x[..., 1, 3, :])
        np.testing.assert_array_equal(x[:, :, :, 0, :, 4], x[:, :, :, 1, :, 4])

    def test_posterior(self):
        conf, sign = p.fidelity()
        self.assertTrue((conf > 0).all() and (conf < 1).all())
        np.testing.assert_array_equal(
            conf[:, 0],
            conf.reshape(3, 3, 3, 3, 2).transpose(1, 0, 3, 2, 4)[..., 1].ravel(),
        )
        self.assertEqual(len(sign), 81)
