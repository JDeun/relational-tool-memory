import unittest

import numpy as np
import rtm_repair_memocap_policy as policy
import rtm_repair_memocap_score as score
import rtm_repair_memocap_verify as verify


def fixture():
    instructions = [
        ['Use "Miro" over "Luma"', 'Use "Luma" over "Miro"'],
        ['"Luma" 대신 "Miro"', '"Miro" 대신 "Luma"'],
    ]
    d = {
        "styles": np.arange(32) % 16,
        "runs": np.tile(["(1,)", "2", "22"], (32, 3, 1)),
        "instructions": np.tile(instructions, (32, 1, 1)),
        "aliases": np.tile(["Miro", "Luma"], (32, 1)),
    }
    path = np.full((2, 32, 2, 2, 2, 2, 2, 16), -1, np.int8)
    path[..., 0] = 1
    gate = np.zeros((2, 32, 2, 2, 2, 4), dtype=bool)
    gate[..., 1] = True
    return d, {"paths": path, "gates": gate}


class MemoCapVerify(unittest.TestCase):
    def test_asymmetric_ties_and_policies(self):
        d, x = fixture()
        rng = np.random.default_rng(7517)
        x["paths"][:] = rng.integers(-1, 2, size=x["paths"].shape)
        x["gates"][:] = rng.integers(2, size=x["gates"].shape)
        d["instructions"][::3] = d["instructions"][::3, :, ::-1].copy()
        z = policy.policy(d, x)
        verify.verify(d, x, z, score.evaluate(z))

    def test_balanced_constants(self):
        d, x = fixture()
        z = policy.policy(d, x)
        y = {
            "accuracy": np.broadcast_to(
                np.array([0.75, 0.5, 0.75, 0.75, 0.75])[None, :, None], (2, 5, 5)
            ),
            "upper": np.broadcast_to(
                np.array([0, 0, 0.25, 0.5])[None, :, None], (2, 4, 4)
            ),
            "excluded": np.tile([True, True, False, False], (2, 1)),
            "perfectFails": np.ones(2, bool),
        }
        verify.verify(d, x, z, y)
        for key in z:
            altered = dict(z)
            altered[key] = z[key].copy()
            altered[key].flat[0] = 0 if altered[key].flat[0] else 1
            with self.assertRaises(AssertionError):
                verify.verify(d, x, altered, y)
        with self.assertRaises(AssertionError):
            verify.verify(d, x, z, dict(y, upper=y["upper"] + 0.001))

    def test_style_grouping_and_perfect_advantage(self):
        d, x = fixture()
        # One model always wins when active. The other loses on the
        # second item of each style and cannot exploit style alone.
        for m, k, s, w in np.ndindex(2, 2, 2, 2):
            x["paths"][:, :, :, m, k, s, w, :] *= 1 - 2 * (w if m == k else s)
        x["paths"][1, 16:] *= -1
        z = verify._rebuild(d, x)
        y = verify._recount(z, d["styles"])
        np.testing.assert_array_equal(
            y["upper"],
            np.repeat([[[0.5], [1], [1], [1]], [[0], [0.5], [0.5], [0.5]]], 4, axis=2),
        )
        np.testing.assert_array_equal(y["perfectFails"], [False, True])
        np.testing.assert_array_equal(y["accuracy"][:, 4, :2], [[1, 0.5], [0.75, 0.75]])

    def test_bad_inputs(self):
        d, x = fixture()
        d["runs"][7, 2, 2] = "2"
        with self.assertRaises(ValueError):
            verify._rebuild(d, x)
        d, x = fixture()
        d["instructions"][3, 0, 1] = '"Miro" "Miro"'
        with self.assertRaises(ValueError):
            verify._rebuild(d, x)
