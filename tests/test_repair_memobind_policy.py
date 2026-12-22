import unittest

import numpy as np
import rtm_repair_memobind_policy as p
import rtm_repair_memobind_verify as v


def synthetic():
    rng = np.random.default_rng(7475)
    raw = []
    for _ in (0, 1):
        r = {
            k: rng.normal(size=shape).astype("f")
            for k, shape in {
                "logits": (10, 2, 1024, 2),
                "name": (32, 2, 2, 2, 2),
                "function": (32, 2, 2, 2, 2),
                "role": (32, 2, 2, 2, 2, 2, 2),
            }.items()
        }
        r["logits"][0, 1] = r["logits"][0, 0]
        r["logits"][9] = r["logits"][2]
        r.update(
            parameters=np.array([1, 1]),
            replayError=np.zeros(1024),
            trainError=np.zeros(384),
            counts=np.array([384, 1024, 256, 256, 1024]),
            tokens=np.ones(2944, int),
        )
        raw.append(r)
    d = {
        "display": p.src.ROWS,
        "styles": np.arange(32) % 16,
        "runs": np.tile(
            [["(3,)", "1", "2"], ["(5,)", "6", "8"], ["(0,)", "0", "1"]], (32, 1, 1)
        ),
    }
    return d, raw


class PolicyTest(unittest.TestCase):
    def test_independent(self):
        d, r = synthetic()
        z = p.policy(d, r)
        expected = v.decisions(d, r)
        np.testing.assert_array_equal(z["votes"][..., :7], expected["votes"])
        np.testing.assert_array_equal(z["gates"], expected["gates"])
        np.testing.assert_array_equal(z["tokens"][0], r[0]["counts"])
        self.assertEqual(z["votes"].shape, (2, 32, 2, 2, 2, 2, 2, 16))

    def test_labels(self):
        _, r = synthetic()
        for k in ["role", "function", "name"]:
            r[0][k].fill(0)
        g = p.questions(r[0])[0]
        self.assertTrue(g[..., 0].all())
        self.assertFalse(g[..., 1:3].any())
        self.assertTrue((g[..., 4] == np.eye(2, dtype=bool)).all())

    def test_restoration(self):
        d, r = synthetic()
        r[1]["logits"][9, 0, 0, 1] += 1
        with self.assertRaises(ValueError):
            p.policy(d, r)
