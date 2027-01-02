"""Synthetic reader inputs with a shuffled state order per sentence."""

import unittest

import numpy as np
from rtm_repair_memotutor_features import inputs


def fixture():
    rng = np.random.default_rng(716)
    q, m, p = np.indices((2, 2, 2)).reshape(3, 8)
    patterns = np.stack((q, m, p, m == p), axis=1)
    rules = np.stack([1 - patterns, patterns], axis=2).reshape(8, 8)
    state = np.stack([rng.permutation(8) for _ in range(256)])
    a, b = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((a, a ^ m[state], b, b ^ p[state], q[state]), axis=-1)
    # Cover every rule at each of the eight possible diagnostics.
    label = np.arange(128) % 8
    choice = np.arange(256) // 8 % 8
    train = rules[state[:128], label[:, None]]
    data = {"bits": bits.astype(np.uint8), "train": train}
    x = {
        "choice": choice,
        "probe": (2 * patterns[choice] - 1).astype(np.float32),
        "peak": rng.uniform(-1, 1, size=(256, 4, 2)).astype(np.float32),
        "reply": 2 * rules[choice[:128], label] - 1,
    }
    return data, x, state, label


class TestTutorFeatures(unittest.TestCase):
    def test_all_candidates_and_fields(self):
        d, x, states, label = fixture()
        y = inputs(d, x)
        self.assertEqual(set(y), {"raw", "support", "match", "keep", "label", "reply"})
        for key, shape in (
            ("raw", (256, 8, 8, 6)),
            ("support", (256, 8)),
            ("match", (256, 8)),
            ("reply", (128,)),
        ):
            self.assertEqual(y[key].shape, shape)
            self.assertEqual(y[key].dtype, np.float64)
        self.assertEqual(y["label"].dtype, np.int64)
        self.assertEqual(y["keep"].dtype, np.bool_)
        np.testing.assert_array_equal(
            y["keep"], states[:128] != x["choice"][:128, None]
        )
        np.testing.assert_array_equal(y["label"], label)
        np.testing.assert_array_equal(y["reply"], x["reply"])
        signed = 2.0 * d["bits"] - 1
        a, b, c, e, high = signed.transpose(2, 0, 1)
        axis = (high, -a * b, -c * e, a * b * c * e)
        for candidate in range(8):
            k, side = divmod(candidate, 2)
            sign = 1 if side else -1
            np.testing.assert_array_equal(y["raw"][:, :, candidate, 0], axis[k])
            np.testing.assert_array_equal(y["raw"][:, :, candidate, 1], sign)
            np.testing.assert_array_equal(
                y["raw"][:, :, candidate, 2:], signed[:, :, :4]
            )
            np.testing.assert_array_equal(
                y["support"][:, candidate], x["peak"][:, k, side]
            )
            np.testing.assert_array_equal(
                y["match"][:, candidate], x["probe"][:, k] * sign
            )

    def test_diagnostic_does_not_train_the_label(self):
        d, x, _, _ = fixture()
        baseline = inputs(d, x)
        d["train"][~baseline["keep"]] ^= 1
        same = inputs(d, x)
        for key in baseline:
            np.testing.assert_array_equal(same[key], baseline[key])
        x["reply"] *= -1
        d["train"][~baseline["keep"]] = -999
        changed = inputs(d, x)
        for key in baseline:
            expected = -baseline[key] if key == "reply" else baseline[key]
            np.testing.assert_array_equal(changed[key], expected)

    def test_unknown_rule_and_ambiguous_grid(self):
        d, x, _, _ = fixture()
        first = np.flatnonzero(inputs(d, x)["keep"][0])[0]
        d["train"][0, first] ^= 1
        with self.assertRaisesRegex(ValueError, "exactly one rule"):
            inputs(d, x)
        d, x, _, _ = fixture()
        d["bits"][0] = d["bits"][0, 0]
        with self.assertRaisesRegex(ValueError, "canonical"):
            inputs(d, x)

    def test_malformed_evidence(self):
        d, x, _, _ = fixture()
        for key, bad in (
            ("choice", x["choice"] + 8),
            ("choice", x["choice"] ^ 1),
            ("probe", x["probe"][:, :3]),
            ("probe", -x["probe"]),
            ("peak", np.full_like(x["peak"], np.nan)),
            ("peak", x["peak"] + 2),
            ("reply", np.zeros(128)),
            ("reply", np.ones(256)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                inputs(d, {**x, key: bad})
        with self.assertRaises(ValueError):
            inputs({**d, "train": np.tile(d["train"], (2, 1))}, x)
