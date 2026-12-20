"""Pure synthetic checks for the independent development-direction replay."""

import json
import unittest

import numpy as np
import rtm_direction_audit as audit


def directions(dev):
    pairs = dev.astype(float).reshape(64, 2, -1)
    diffs = []
    for first, second in pairs:
        delta = first - second
        diffs.append(delta / np.linalg.norm(delta))
    out = []
    for omit in range(17):
        x = np.mean([d for j, d in enumerate(diffs) if j // 4 != omit], axis=0)
        out.append(x / np.linalg.norm(x))
    return np.asarray(out, dtype=np.float32)


def fixture():
    rng = np.random.default_rng(5904)
    width = 13
    indices = rng.permutation(224)
    pairs = indices[:128].reshape(64, 2)
    fold = np.full(224, 16, np.int64)
    for j, pair in enumerate(pairs):
        fold[pair] = j // 4
    lengths = rng.integers(8, 19, 224)
    record_lengths = rng.integers(4, 12, 56)
    old = {
        "keys": rng.normal(size=(56, width)).astype(np.float32),
        "value": rng.normal(size=width).astype(np.float32),
        "signal": rng.normal(size=224),
        "counts": np.tile([4, 0], (224, 1)),
        "tokens": rng.integers(100, size=lengths.sum()),
        "lengths": lengths,
        "margins": rng.uniform(-1, 1, size=lengths.sum()).astype(np.float32),
        "recordTokens": rng.integers(100, size=record_lengths.sum()),
        "recordLengths": record_lengths,
        "recordIds": np.arange(56),
        "links": rng.integers(56, size=(224, 2)),
        "logits": rng.normal(size=(3, 224, 2)),
    }
    v = {k: x.copy() for k, x in old.items()}
    v["headReference"] = v.pop("value")
    v["logits"][[0, 2]] += 0.25
    v["lastH"] = rng.normal(size=(224, width)).astype(np.float32)
    # The two model passes need not have exactly the same fp32 outputs.
    v["devH"] = v["lastH"][pairs.ravel()] + rng.normal(
        scale=1e-4, size=(128, width)
    ).astype(np.float32)
    v["directions"] = directions(v["devH"])
    return v, old, pairs, fold


class DirectionAuditTest(unittest.TestCase):
    def test_all_folds_and_cross_batch_diagnostics(self):
        v, old, pairs, fold = fixture()
        before = {k: row.copy() for k, row in v.items()}
        result = audit.verify(v, old, pairs, fold)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["offLogitMax"], 0)
        self.assertLessEqual(result["directionMax"], 1e-8)
        self.assertLess(result["directionNormError"], 1e-6)
        self.assertGreater(result["devRelativeMax"], 0)
        errors, cosines = [], []
        for i, j in enumerate(pairs.ravel()):
            a, b = v["devH"][i].astype(float), v["lastH"][j].astype(float)
            errors.append(np.linalg.norm(a - b) / np.linalg.norm(b))
            cosines.append(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        self.assertAlmostEqual(result["devRelativeMax"], max(errors), places=12)
        self.assertAlmostEqual(result["devCosineMin"], min(cosines), places=12)
        for key, value in before.items():
            np.testing.assert_array_equal(v[key], value)

    def test_all_original_inputs_and_off_logits_are_frozen(self):
        v, old, pairs, fold = fixture()
        for key in old:
            dst = "headReference" if key == "value" else key
            changed = v[dst].copy()
            row = changed[1] if key == "logits" else changed
            row.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify({**v, dst: changed}, old, pairs, fold)

    def test_new_tool_states_never_enter_fit(self):
        v, old, pairs, fold = fixture()
        v["lastH"][fold == 16] *= -100
        audit.verify(v, old, pairs, fold)
        v["lastH"][fold == 16] = np.nan
        with self.assertRaises(ValueError):
            audit.verify(v, old, pairs, fold)

    def test_common_direction_and_reversed_orientation_rejected(self):
        v, old, pairs, fold = fixture()
        for bad in (
            np.broadcast_to(v["directions"][-1], (17, 13)),
            -v["directions"],
            v["directions"].astype(float),
            directions(v["lastH"][pairs.ravel()]),
        ):
            with self.assertRaises(ValueError):
                audit.verify({**v, "directions": bad}, old, pairs, fold)
        with self.assertRaises(ValueError):
            audit.verify(v, old, pairs[:, ::-1], fold)

    def test_bad_split_or_duplicate_examples(self):
        v, old, pairs, fold = fixture()
        bad = pairs.copy()
        bad[0, 0] = bad[1, 0]
        with self.assertRaises(ValueError):
            audit.verify(v, old, bad, fold)
        with self.assertRaises(ValueError):
            audit.verify(v, old, pairs, np.roll(fold, 1))
        with self.assertRaises(ValueError):
            audit.verify(v, old, pairs.astype(float), fold)

    def test_cross_batch_limit_is_per_row(self):
        v, old, pairs, fold = fixture()
        ref = v["lastH"][pairs[0, 0]]
        for delta in (0.009, 0.011):
            v["devH"][0] = ref * (1 + delta)
            v["directions"] = directions(v["devH"])
            if delta < 0.01:
                audit.verify(v, old, pairs, fold)
            else:
                with self.assertRaisesRegex(ValueError, "one percent"):
                    audit.verify(v, old, pairs, fold)

    def test_zero_pair_is_undefined(self):
        v, old, pairs, fold = fixture()
        v["devH"][1] = v["devH"][0]
        v["lastH"][pairs[0, 1]] = v["devH"][0]
        with self.assertRaisesRegex(ValueError, "Undefined"):
            audit.verify(v, old, pairs, fold)
