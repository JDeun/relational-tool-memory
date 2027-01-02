"""Hand-authored kernel checks, with no Dory inputs or benchmark rows."""

import unittest

import numpy as np
import rtm_repair_memodaydory_sloop_fit as fit


def fixture():
    calls = [
        [[0, 1, 0], [1, 0, 1]],
        [[1, 1, 0], [0, 1, 0]],
        [[0, 1, 0], [0, 0, 1]],
        [[1, 1, 0], [0, 0, 1]],
    ]
    v = np.array(
        [[-1, 0], [2, 0], [1, 0], [-2, 0], [1, 0], [-1, 0], [0, 1], [0, 0]],
        dtype=np.float32,
    )
    cache = {arm: v.copy() for arm in fit.ARMS if arm not in ("interaction", "merged")}
    cache["lexical"] = v[:, :1].copy()
    cache["zero"][:] = 0
    cache["inverted"][:4] = np.nan
    cache["inverted"][4:] *= -1
    cache["output"][:4] *= -1
    cache["front"] = 3 * v
    cache["back"] = np.array([[0, 4], [0, 4], [0, -4], [0, -4]] * 2, dtype=np.float32)
    orig = v[4:6]
    cache["restore"] = np.stack([orig, -orig, orig, -orig])
    return cache, {"calls": calls}


def run(cache, train):
    return fit._fit(cache, train, 4, 2, 1, 2)


class SloopFit(unittest.TestCase):
    def test_arms_and_kernel(self):
        cache, training = fixture()
        pred, raw, proof = run(cache, training)
        self.assertEqual(tuple(pred), fit.ARMS)
        self.assertEqual(pred["internal"], {"bits": "1000", "ask": "0011"})
        self.assertEqual(pred["inverted"], {"bits": "0100", "ask": "0011"})
        self.assertEqual(pred["zero"], {"bits": "0000", "ask": "1111"})
        self.assertEqual(pred["output"], pred["inverted"])
        self.assertTrue(all(type(b) is bool and b for b in proof.values()))
        self.assertTrue(all(v.dtype == np.float64 for v in raw.values()))
        index = fit.ARMS.index
        np.testing.assert_array_equal(raw["trainLabels"], [-1, 1, 1, -1])
        np.testing.assert_array_equal(
            raw["alpha"][index("internal")], raw["alpha"][index("inverted")]
        )
        np.testing.assert_allclose(
            raw["alpha"][index("internal")], raw["trainLabels"] / 4.1
        )
        np.testing.assert_allclose(
            raw["scores"][index("internal")], [4 / 4.1, -4 / 4.1, 0, 0]
        )
        self.assertEqual(raw["rowNorm"][index("merged"), 0], 2.5)

        # Independent primal ridge. Interactions use explicit quadratic features
        # on the concatenation of four unit-length vectors scaled by 1/2.
        def normalize(x):
            x = x.astype(float)
            size = np.sqrt((x * x).sum(axis=1))
            x[size > 0] /= size[size > 0, None]
            return x

        def check(name, x):
            w = np.linalg.solve(
                x[:4].T @ x[:4] + 0.1 * np.eye(x.shape[1]), x[:4].T @ raw["trainLabels"]
            )
            np.testing.assert_allclose(
                x[4:] @ w, raw["scores"][index(name)], atol=1e-12
            )

        check("merged", normalize((cache["front"] + cache["back"]) / 2))
        z = (
            np.concatenate(
                [
                    normalize(cache[a])
                    for a in ("matched2", "matched4", "zero", "lexical")
                ],
                axis=1,
            )
            / 2
        )
        check(
            "interaction",
            np.concatenate([z, np.stack([np.outer(x, x).ravel() for x in z])], axis=1)
            / np.sqrt(2),
        )

    def test_restore_and_independence(self):
        cache, training = fixture()
        _, ref, _ = run(cache, training)
        cache["internal"][7] = [3, 4]
        cache["restore"][2, 0, 1] = -0.0
        _, result, proof = run(cache, training)
        self.assertFalse(proof["restoredRead"])
        self.assertTrue(proof["reappliedRead"])
        self.assertTrue(proof["baselineRead"])
        np.testing.assert_array_equal(result["alpha"], ref["alpha"])
        np.testing.assert_array_equal(result["scores"][:, :3], ref["scores"][:, :3])
        cache["restore"][0, 0, 0] = 8
        self.assertFalse(run(cache, training)[2]["baselineRead"])
        training["calls"][1][0] = [0, 1, 1]
        with self.assertRaises(ValueError):
            run(cache, training)
