"""Small hand-designed LUFF features with orthogonal training rows."""

import unittest

import numpy as np
import rtm_repair_memodaydory_luff_fit as luff


def _toy():
    a, b = [0, 1, 0], [0, 0, 1]
    training = {"calls": [[a, b], [a, a], [b, b], [b, a]]}
    x = np.vstack([np.eye(4), np.eye(4)])
    x *= np.arange(1, 9)[:, None]
    cache = {
        "internal": np.stack([x, -x]),
        "output": np.stack([-x, x]),
        "inverted": np.stack([-x, x]),
        "front": -x,
        "back": x,
        "zero": x,
        "direct2": x,
        "lexical": x,
        "m": np.array([1, 1, -1, -1, -1 / 3, 1 / 3, -1, 1]),
        "role": np.array([0, 0, 0, 0, 0, 1, 1, 0]),
        "restore": np.stack([x[4:6], -x[4:6], x[4:6], -x[4:6]]),
    }
    return cache, training


def _fit(cache, training):
    return luff._fit(cache, training, 4, 4, 4, 2)


class Luff(unittest.TestCase):
    def test_decisions(self):
        predictions, raw, proof = _fit(*_toy())
        self.assertTrue(all(proof.values()))
        self.assertEqual(
            predictions["internal"],
            {
                "bits": "1001",
                "flip": "0110",
                "weak": "1100",
                "ask": "1100",
                "prior": "0101",
                "role": "0110",
            },
        )
        for name in ("reversed", "output"):
            self.assertEqual(predictions[name], predictions["internal"])
        self.assertEqual(predictions["inverted"]["bits"], "0110")
        for name in ("zero", "unsigned"):
            self.assertEqual(predictions[name]["flip"], predictions[name]["bits"])
            self.assertEqual(predictions[name]["ask"], "0000")
        for name in ("direct2", "direct4", "lexical", "interaction", "back"):
            self.assertEqual(predictions[name]["bits"], "0000")
            self.assertEqual(predictions[name]["flip"], "1111")
        self.assertEqual(predictions["front"]["bits"], "1111")
        self.assertTrue(all(arr.dtype == np.float64 for arr in raw.values()))

    def test_quadratic_and_transfers(self):
        cache, training = _toy()
        cache["inverted"][:, :4] = np.nan
        cache["front"] = cache["front"].copy()
        cache["front"][:4] = np.nan
        _, raw, _ = _fit(cache, training)
        q = luff.ARMS.index("quadratic")
        p = cache["m"][:4] * cache["m"][4:]
        for key, sgn in (("scores", 1), ("flipScores", -1)):
            wanted = raw["trainLabels"] * (1 + sgn * p + p * p) / 3 / 1.1
            np.testing.assert_allclose(raw[key][q], wanted)
        for name, source in (
            ("front", "direct4"),
            ("back", "direct4"),
            ("inverted", "internal"),
        ):
            np.testing.assert_array_equal(
                raw["alpha"][luff.ARMS.index(name)],
                raw["alpha"][luff.ARMS.index(source)],
            )

    def test_replay_bytes_and_bad_inputs(self):
        cache, training = _toy()
        cache["restore"][2, 0, 1] = -0.0
        self.assertFalse(_fit(cache, training)[2]["restoredRead"])
        cache["m"][0] = 0
        with self.assertRaises(ValueError):
            _fit(cache, training)
        cache, training = _toy()
        training["calls"][0][0] = [1, 1, 1]
        with self.assertRaises(ValueError):
            _fit(cache, training)
