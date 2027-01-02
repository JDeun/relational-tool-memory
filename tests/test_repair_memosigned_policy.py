import unittest

import numpy as np
import rtm_repair_memosigned_policy as p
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
            liveNorm=np.repeat([[0], [1], [1], [1]], 64, axis=1),
            liveError=np.zeros((4, 64, 2)),
            midError=np.zeros((7, 4, 2, 1024)),
        )
        r["liveLogits"] = np.stack(
            [
                r["off"][d["liveRows"]],
                *[x[0, s, 0, d["liveWorld"], d["liveRows"]] for s in range(3)],
            ]
        )
    return d, raw


class VoteTest(unittest.TestCase):
    def test_hidden(self):
        d, r = panel()
        z = p.policy(d, r)
        np.testing.assert_array_equal(z["paths"][..., 0, 4], z["paths"][..., 2, 4])
        self.assertEqual(z["paths"].shape, (2, 32, 8, 2, 2, 3, 8))
        self.assertEqual(z["votes"].shape, (2, 32, 2, 2, 2, 2, 2, 7, 3, 9))
        np.testing.assert_array_equal(
            z["paths"][:, :, :, 0, :, 2, 7], z["paths"][:, :, :, 1, :, 2, 7]
        )

    def test_replay(self):
        d, r = panel()
        r[0]["midError"] += 0.00005
        with self.assertRaises(ValueError):
            p.policy(d, r)

    def test_history(self):
        v = np.zeros((2, 32, 8, 2, 7, 3, 2))
        v[0, 1, 1, 0, 4, 1, 0] = 1
        with self.assertRaises(AssertionError):
            p.histories(v)
