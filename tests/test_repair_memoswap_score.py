import unittest

import numpy as np
import rtm_repair_memoswap_score as s
import rtm_repair_memoswap_verify as v


class JudgeTest(unittest.TestCase):
    def test_match(self):
        rng = np.random.default_rng(7473)
        g = rng.random((2, 2, 8, 4, 2, 2, 2, 4)) > 0.5
        z = {
            "gates": g,
            "votes": rng.integers(-1, 2, (*g.shape[:-1], 2, 5, 3)),
            "query": np.zeros((2, 4, 2, 2)),
            "methods": s.p.METHODS,
        }
        out = s.evaluate(z)
        for k, x in v.rebuild(z).items():
            np.testing.assert_array_equal(x, out[k])
        self.assertEqual(out["accuracy"].shape, (2, 5, 3))
        self.assertEqual(out["byStyle"].shape, (2, 4, 2, 4))
        for mapping, slip, name, world in np.ndindex(2, 2, 2, 2):
            target = world if name != mapping else slip
            z["votes"][:, mapping, :, :, :, slip, name, world] = 1 - 2 * target
        self.assertTrue((s.evaluate(z)["accuracy"] == 1).all())

    def test_binding_end_to_end(self):
        # The unbound reader predicts the name perfectly but always takes F to mean function.
        raw = np.zeros((3, *s.p.SHAPE, 2, 2))
        raw[0, ..., 0, 0] = np.array([1.0, -1.0])[:, None]
        raw[1, ..., 0, 0] = 1.0
        raw[2, ..., 0, 0] = -1.0
        fixed = np.tile([1.0, -1.0], (8, 1))
        gates = np.zeros((2, 2, *s.p.SHAPE, 5), bool)
        gates[..., :] = np.array([False, True])[:, None]
        gates[:, 1, ..., 2:] = ~gates[:, 1, ..., 2:]
        votes = np.stack(
            [
                np.stack([s.p.choices(raw.reshape(3, 512, 2), fixed, g) for g in model])
                for model in gates
            ]
        )
        out = s.evaluate(
            {
                "gates": gates[..., :4],
                "votes": votes,
                "query": np.zeros((2, 4, 2, 2)),
                "methods": s.p.METHODS,
            }
        )
        self.assertTrue((out["byMapping"][:, 0] == 1).all())
        self.assertTrue((out["byMapping"][:, 1, :2] == 0.5).all())
        self.assertTrue((out["accuracy"][:, :2] == 0.75).all())
        self.assertTrue((out["accuracy"][:, 2:] == 1).all())
        self.assertTrue((out["both"] == [0.0, 0.0, 1.0, 1.0]).all())
