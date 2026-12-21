"""Check frozen-policy transfer, localized corrections and exact expected gaps."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_unique_verify as audit


def fixture():
    rng = np.random.default_rng(6001)
    index = rng.permutation(list(np.ndindex(8, 2, 2, 8)))
    beta = rng.normal(size=(2, 8, 3, 7))
    beta[:, :, :2, 5:] = 0
    slope = rng.normal(size=(2, 8))
    h = rng.uniform(-1, 1, (2, 256))
    data = {
        "index": index,
        "beta": beta.copy(),
        "slope": slope.copy(),
        "character": np.stack([h[0], -h[0], h[1], -h[1]]),
    }
    return data, {"beta": beta, "slope": slope}


def capture(data, seed):
    rng = np.random.default_rng(seed)
    group = data["index"][:, 0]
    logits = rng.normal(size=(11, 256, 2, 2))
    logits[9] = logits[5 + (group == 2), np.arange(256)]
    logits[10] = logits[5]
    scores = rng.uniform(-1, 1, (11, 256, 3))
    scores[2] = -scores[1]
    scores[4] = -scores[3]
    scores[5:9] = scores[1:5]
    scores[9] = scores[5 + (group == 2), np.arange(256)]
    scores[0] = scores[10] = scores[1]
    return {
        "historyParts": rng.normal(size=(64, 3, 8)),
        "historyState": rng.normal(size=(64, 2, 8)),
        "historyTokens": np.full((64, 2), 40),
        "head": rng.normal(size=(2, 8)),
        "gain": rng.normal(size=8),
        "logits": logits,
        "score": scores,
        "individual": rng.uniform(-1, 1, (256, 2)),
        "ordinaryError": np.zeros(24),
        "ordinaryFirst": np.arange(24),
        "ordinaryLast": np.arange(24),
    }


class UniqueVerification(unittest.TestCase):
    def setUp(self):
        self.data, self.old = fixture()
        self.index = self.data["index"]
        self.group = self.index[:, 0]
        self.raw = capture(self.data, 102)

    def predict(self, raw, model=0):
        return audit.readers(
            raw,
            self.group,
            self.data["character"],
            self.old["beta"][model],
            self.old["slope"][model],
            raw["individual"],
        )

    def test_feature_order_and_agreement(self):
        choices, gate, passed, errors = self.predict(self.raw)
        self.assertTrue(passed)
        np.testing.assert_array_equal(errors, 0)
        signs = np.array([1, -1])
        m = self.raw["logits"] @ signs @ signs
        beta = self.old["beta"][0, self.group]
        slope = self.old["slope"][0, self.group]
        a = m[0]
        for k, inversion in enumerate(((1, 1), (-1, -1), (-1, 1), (1, -1))):
            y, combined = m[k + 1], m[k + 5]
            s, o, w = self.raw["score"][k + 1].T
            signals = np.column_stack([s, o, w, self.data["character"][k]])
            individual = self.raw["individual"] * inversion
            use = (np.sign(individual) == np.sign(s)[:, None]).all(1)
            np.testing.assert_array_equal(gate[k], use)
            inside = np.column_stack([y, signals])
            direct = np.column_stack([a, signals])
            expanded = np.column_stack([direct, a * abs(s), s * abs(a)])
            methods = [
                np.sum(fields * beta[:, i, : fields.shape[1]], axis=-1)
                for i, fields in enumerate((inside, direct, expanded))
            ]
            z = np.sum(signals * beta[:, 1, 1:5], axis=1)
            strength = 2 / (1 + np.exp(-z)) - 1
            all_values = np.stack(
                [
                    *methods,
                    a,
                    *signals.T,
                    y,
                    combined,
                    a + slope * s,
                    np.where(use, y, a),
                    np.where(use, s, a),
                    z,
                    a + slope * strength,
                ]
            )
            np.testing.assert_array_equal(choices[k], np.sign(all_values))
        self.raw["individual"][0, 0] = 1e-12
        self.raw["score"][1:5, 1, 0] = 0
        self.assertFalse(self.predict(self.raw)[1][:, :2].any())

    def test_combined_excludes_blank_term(self):
        before = self.predict(self.raw)[0]
        self.old["beta"][0, :, 1, 0] *= -10000
        after = self.predict(self.raw)[0]
        np.testing.assert_array_equal(before[:, 13:], after[:, 13:])
        self.assertTrue((before[:, 1] != after[:, 1]).any())

    def test_restore_logits_and_votes(self):
        for g in (2, 4):
            t = np.flatnonzero(self.group == g)[0]
            for stage in (9, 10):
                raw = capture(self.data, 5)
                raw["logits"][stage, t, 0, 0] += 0.0021
                self.assertFalse(self.predict(raw)[2])
                # Passing the logit tolerance alone is insufficient.
                raw["logits"][[5, 6, 9, 10], t] = 0
                raw["logits"][stage, t, 0, 0] = 1e-4
                self.assertFalse(self.predict(raw)[2])
        self.raw["ordinaryLast"][23] += 1
        self.assertFalse(self.predict(self.raw)[2])
        self.raw["ordinaryFirst"][23] += 1
        self.raw["ordinaryError"][21] = 0.003
        self.assertFalse(self.predict(self.raw)[2])

    def test_mixture_and_direct_controls(self):
        t = 1 - 2 * self.index[:, 2]
        choices = np.zeros((2, 4, 15, 256), dtype=np.int8)
        choices[:, 0, 8] = t
        choices[:, 0, 9] = t
        choices[:, 1, 9] = -t
        choices[:, 0, 8, self.group == 6] = 0
        expected = audit.expected(choices, self.index)
        np.testing.assert_allclose(
            expected["rate"][1, 1, :, 0, 9, 0], [0.95, 0.86, 0.68, 0.5, 0.05]
        )
        np.testing.assert_allclose(
            expected["delta"], [[0.45 * 7 / 8, 0.45 / 8, 0.45]] * 2
        )
        np.testing.assert_allclose(expected["leave"][6], [[0.45, 0, 0.45]] * 2)
        choices[:, 2:] = -t
        choices[:, 0, [0, 11]] = t
        alternate = audit.expected(choices, self.index)
        np.testing.assert_array_equal(alternate["delta"], expected["delta"])
        for method in (1, 2, 3, 4, 5, 6, 7, 10, 12, 13, 14):
            modified = choices.copy()
            modified[:, 0, method] = t
            recalculated = audit.expected(modified, self.index)
            np.testing.assert_allclose(recalculated["delta"][:, 2], 0)

    def test_verify_end_to_end(self):
        captures = [self.raw, capture(self.data, 103)]
        history = [{name: x.copy() for name, x in raw.items()} for raw in captures]
        predictions = [self.predict(raw, j) for j, raw in enumerate(captures)]
        fields = [np.stack(values) for values in zip(*predictions, strict=True)]
        policy = dict(zip(("choice", "gate", "passed"), fields[:3], strict=True))
        score = audit.expected(policy["choice"], self.index)
        physical = self.enterContext(
            patch.object(audit.check, "physical", return_value=np.zeros(6))
        )
        self.enterContext(
            patch.object(
                audit.check,
                "individual",
                side_effect=lambda data, raw: raw["individual"],
            )
        )

        def run():
            return audit.verify(self.data, self.old, history, captures, policy, score)

        result = run()
        self.assertEqual(physical.call_count, 2)
        self.assertEqual(result["checked"], 960000)
        self.assertEqual(result["decisions"], 30720)
        self.assertEqual(result["gates"], 2048)
        for field in (
            "choice",
            "passed",
            "gate",
            "beta",
            "slope",
            "rate",
            "delta",
            "leave",
        ):
            arr = next(d[field] for d in (self.data, policy, score) if field in d)
            initial = arr.flat[0]
            arr.flat[0] = not initial if arr.dtype.kind == "b" else initial + 1
            with self.subTest(key=field), self.assertRaises(ValueError):
                run()
            arr.flat[0] = initial
        for key in ("historyParts", "historyState", "historyTokens", "head", "gain"):
            prev = history[1][key].flat[0]
            history[1][key].flat[0] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "R7073"):
                run()
            history[1][key].flat[0] = prev
        physical.side_effect = ValueError("Invalid geometry")
        with self.assertRaisesRegex(ValueError, "geometry"):
            run()
