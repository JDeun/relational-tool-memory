import unittest

import numpy as np
import rtm_repair_memopos_policy as p
import rtm_repair_memopos_verify as v


def sample():
    rng = np.random.default_rng(7488)
    raw = []
    for _ in range(2):
        x = rng.normal(size=(13, 2, 1024, 2)).astype(np.float32)
        x[0, 1] = x[0, 0]
        x[7] = x[1]
        raw.append(
            {
                "logits": x,
                "native": x[0, 0].copy(),
                "seconds": np.ones(4),
                "parameters": np.ones(4),
                "scaledLogits": x[1].copy(),
                "trainError": np.zeros(32),
                "replayError": np.zeros(1024),
            }
        )
    d = {
        "styles": np.arange(32) % 16,
        "display": p.src.ROWS,
        "gate": rng.integers(2, size=(2, 32, 2, 2, 2)).astype(bool),
    }
    for k in ("oldPhi", "testPhi", "knownOld", "knownNew"):
        d[k] = rng.normal(size=(2 if k.startswith("known") else 32, 3, 2, 10))
    return d, raw


class LockedTest(unittest.TestCase):
    def test_independent(self):
        d, r = sample()
        a = p.policy(d, r)
        for k, y in v.decisions(d, r).items():
            np.testing.assert_array_equal(a[k][..., :7], y)
        self.assertEqual(a["paths"].shape, (2, 32, 2, 2, 2, 2, 2, 16))

    def test_tie(self):
        d, r = sample()
        d["testPhi"][0, 2, 1] = d["testPhi"][0, 2, 0]
        with self.assertRaises(ValueError):
            p.policy(d, r)
        for q in r:
            q["logits"][1, :, :32] = q["logits"][0, :, :32]
            q["logits"][3, :, :32] = q["logits"][0, :, :32]
            q["logits"][7] = q["logits"][1]
        a = p.policy(d, r)
        self.assertTrue((a["paths"][:, 0, ..., 0] == 0).all())

    def test_enforce(self):
        d, r = sample()
        r[1]["logits"][7, 0, 6, 0] += 1
        with self.assertRaises(ValueError):
            p.policy(d, r)

    def test_old_control(self):
        d, r = sample()
        d["oldPhi"][0, 2, 1] = d["oldPhi"][0, 2, 0]
        with self.assertRaises(ValueError):
            p.policy(d, r)
        for q in r:
            q["logits"][2, :, :32] = q["logits"][0, :, :32]
        with self.assertRaises(ValueError):
            p.policy(d, r)
        for q in r:
            q["scaledLogits"][:, :32] = q["logits"][0, :, :32]
        self.assertTrue((p.policy(d, r)["scaled"][:, 0] == 0).all())
        r[0]["scaledLogits"] = r[0]["scaledLogits"][:1]
        with self.assertRaises(ValueError):
            p.policy(d, r)
