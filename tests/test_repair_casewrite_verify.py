"""Synthetic state geometry, withheld examples and independent corruption checks."""

import unittest

import numpy as np
import rtm_repair_aliasbind_tools as earlier
import rtm_repair_casewrite_verify as audit
from rtm_repair_roletrust_policy import fit


def fixture():
    data = audit.src.requests()
    x, y = audit.tools.library()
    coef = np.array([[0.1, 3.0], [0.5, 2.0]])
    data.update(
        inputs=x,
        outputs=y,
        signal=audit.prior.traces(y),
        receipt=1 - 2 * data["historyIndex"][:, 2],
        coef=coef.copy(),
    )
    x, y = earlier.library()
    old = {
        "inputs": x,
        "outputs": y,
        "prompt": audit.prior.questions()[1],
        "coef": coef,
    }
    return data, old


def synthetic(data, seed):
    rng = np.random.default_rng(seed)
    width = 13
    g, lang, *_ = data["index"].T
    group, language, side, variant = data["historyIndex"].T
    logits = rng.normal(size=(5, 64, 2, 2))
    logits[0, 0] = 0
    logits[4] = logits[2]
    raw = {
        "logits": logits,
        "historyLogits": rng.normal(size=(64, 2, 2)),
        "tokens": np.full((64, 2), 65),
        "historyTokens": np.full((64, 2), 43),
        "ordinaryError": np.zeros(6),
        "ordinaryFirst": np.arange(6),
        "ordinaryLast": np.arange(6),
    }

    def vectors(name, *shape):
        raw[name] = rng.normal(size=(64, *shape, width)).astype(np.float32)
        values = raw[name].astype(float)
        return values / np.linalg.norm(values, axis=-1, keepdims=True)

    h = vectors("historyState", 2)
    vectors("state", 2)
    hist, z = vectors("historyKey"), vectors("key")
    axes = []
    for k in range(8):
        select = group != k
        diffs = (h[select, 0] - h[select, 1]) * data["receipt"][select, None]
        axis = diffs.mean(0)
        axes.append(axis / np.linalg.norm(axis))
    raw["axis"] = np.stack(axes)

    def project(key, use):
        a, b = (hist[use & (side == j)].mean(0) for j in range(2))
        d = (a - b) / 2
        return np.clip((key - (a + b) / 2) @ d / (d @ d), -1, 1)

    s = np.array(
        [project(z[i], (group == g[i]) & (language == lang[i])) for i in range(64)]
    )
    sh = np.array(
        [
            project(
                hist[i],
                (group == group[i])
                & (language == language[i])
                & (variant != variant[i]),
            )
            for i in range(64)
        ]
    )
    raw["score"] = np.stack([s, s, s, -s, s])
    state = raw["state"].astype(float)
    norm = np.linalg.norm(state, axis=2)
    delta = np.zeros((5, 64, 2))
    delta[1] = np.linalg.norm(state[:, ::-1] - state, axis=2) / norm
    delta[2:] = 0.02 * abs(s)[None, :, None]
    raw["delta"] = delta
    return raw, sh


class VerifyCases(unittest.TestCase):
    def setUp(self):
        self.data, self.old = fixture()
        self.index, self.past = audit.replay(self.data, self.old)

    def test_inputs(self):
        for field in (
            "history",
            "prompt",
            "index",
            "historyIndex",
            "inputs",
            "outputs",
            "signal",
            "receipt",
            "coef",
        ):
            modified = {**self.data, field: self.data[field].copy()}
            if field == "signal":
                modified[field][0, 0, 1] *= -1
            elif field == "inputs":
                modified[field][0, 0] = self.old["inputs"][0, 0]
            elif field == "outputs":
                modified[field][7, 0, 0, 1] = modified[field][7, 0, 1, 1]
            else:
                modified[field] = modified[field][::-1]
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.replay(modified, self.old)
        self.old["prompt"][0] = self.data["history"][0]
        with self.assertRaisesRegex(ValueError, "Repeated request"):
            audit.replay(self.data, self.old)

    def test_geometry_exclusions(self):
        raw, sh = synthetic(self.data, 21)
        s, historical, errors = audit.geometry(raw, self.index, self.past)
        np.testing.assert_allclose(historical, sh, atol=1e-12)
        np.testing.assert_allclose(s, raw["score"][0], atol=1e-12)
        self.assertLess(errors.max(), 2e-6)
        # Changing a test label cannot change case retrieval or the write axis.
        changed = self.index.copy()
        changed[:, 2:] = 1 - changed[:, 2:]
        np.testing.assert_array_equal(audit.geometry(raw, changed, self.past)[0], s)
        for key in (
            "axis",
            "score",
            "delta",
            "state",
            "historyState",
            "key",
            "historyKey",
        ):
            other = {**raw, key: raw[key].copy()}
            other[key].flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.geometry(other, self.index, self.past)

    def test_direct_and_logits(self):
        raw, sh = synthetic(self.data, 9)
        old_lex = audit.lexical(self.data["history"][:, 0])
        lex = audit.lexical(self.data["prompt"][:, 0])
        coef = self.data["coef"][0]
        choices, passed, _ = audit.readers(
            raw, self.index, self.past, coef, lex, old_lex
        )
        self.assertTrue(passed)
        self.assertEqual(choices[0, 3, 0], 0)
        signs = np.array([1, -1])
        old_margin = raw["historyLogits"] @ signs @ signs
        a, b, y, bad, _ = raw["logits"] @ signs @ signs
        train = np.column_stack([old_margin, old_lex, sh])
        for g in range(8):
            use = self.past[:, 0] != g
            weights = fit(train[use], self.data["receipt"][use])
            np.testing.assert_allclose(
                weights,
                audit.logistic(train[use], self.data["receipt"][use]),
                atol=1e-12,
            )
            rows = self.index[:, 0] == g
            for mode, active in enumerate((y, bad)):
                s = raw["score"][mode + 2]
                direct = np.column_stack([a, lex, s]) @ weights
                x, t = coef
                values = np.stack(
                    [
                        active * x + t * lex,
                        active,
                        a * x + t * lex,
                        a,
                        -b,
                        -b * x + t * lex,
                        lex,
                        s,
                        direct,
                    ]
                )
                np.testing.assert_array_equal(
                    choices[mode][:, rows], np.sign(values[:, rows])
                )

    def test_corruption_and_comparisons(self):
        choices = np.zeros((2, 2, 9, 64))
        truth = 1 - 2 * self.index[:, 2]
        choices[:, 0, 0] = truth
        choices[:, 1, 0] = -truth
        choices[:, :, 3] = truth
        want = audit.expected(choices, self.index)
        rates = want["rate"]
        np.testing.assert_allclose(
            rates[1, 1, :, 0, 0, 0], [0.95, 0.86, 0.68, 0.50, 0.05]
        )
        np.testing.assert_allclose(rates[:, 4], 0.5)
        np.testing.assert_allclose(rates[:, 2, :, :, 3], 1)
        np.testing.assert_allclose(want["delta"], [[0.45, 0]] * 2)
        np.testing.assert_allclose(want["leave"], np.tile(want["delta"], (8, 1, 1)))

    def test_full_verification(self):
        data = self.data
        captures = [synthetic(data, seed)[0] for seed in (5, 7)]
        lex = audit.lexical(data["prompt"][:, 0])
        old_lex = audit.lexical(data["history"][:, 0])
        choices = np.stack(
            [
                audit.readers(raw, self.index, self.past, w, lex, old_lex)[0]
                for raw, w in zip(captures, data["coef"], strict=True)
            ]
        )
        policy = {"choice": choices, "passed": np.ones(2, bool)}
        score = audit.expected(choices, self.index)

        def run():
            return audit.verify(data, self.old, captures, policy, score)

        self.assertEqual(run()["checked"], 5 * 5 * 5 * 2 * 9 * 64)
        for field in (
            "choice",
            "delta",
            "rate",
            "leave",
            "ordinaryError",
            "ordinaryLast",
            "historyTokens",
        ):
            arr = next(
                bank[field] for bank in (policy, score, captures[0]) if field in bank
            )
            prev = arr.flat[0]
            arr.flat[0] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                run()
            arr.flat[0] = prev
        captures[0]["logits"][4, 0, 0, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "restoration"):
            run()
