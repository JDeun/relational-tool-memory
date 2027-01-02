"""Tiny CLEAT tables. Cross-check grouped fits against ungrouped primal ridge."""

import unittest

import numpy as np
import rtm_repair_memodaydory_cleat_fit as fit


def _fixture():
    a, b = [0, 1, 0], [0, 0, 1]
    training = {"calls": [[a, b], [a, a], [b, b], [a, a], [b, b], [b, b]]}
    # Three training contexts include duplicate and contradictory observations.
    chosen = np.array([0, 0, 1, 1, 2, 0, 3, 4, 3, 5, 4, 5])
    other = np.array([2, 1, 0, 0, 1, 2, 4, 3, 5, 4, 5, 3])
    m = np.array([1, -1, 1, 1, -1, 1, -1, 1, 1, 1, -1, -1])
    front = np.arange(12) % 2 == 0
    role = np.array([0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1])
    z = np.array(
        [[2, 0, 0], [0, 3, 0], [1, 0, 1], [4, 0, 0], [0, 1, 0], [1, 2, 3]], dtype=float
    )
    i = np.stack([z, -z + [0, 0, 0.6]])
    idx = chosen[6:9]
    bank = (m[6:9] < 0).astype(int)
    restore = [i[bank, idx], i[1 - bank, idx]]
    cache = {
        "internal": i,
        "branch": i + [0.3, 0.2, 0.1],
        "output": i - [0.8, 0.5, 0],
        "chosen": chosen,
        "other": other,
        "front": np.where(front, chosen, other),
        "back": np.where(front, other, chosen),
        "role": role,
        "m": m,
        "weak": np.array([1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1]),
        "zero": z,
        "direct2": z + [1, 1, 1],
        "channel": np.column_stack([z, np.array([1, 1, 1, 2, 2, 3])]),
        "lexical": np.array([[0, 0], [2, 0], [0, 1], [1, 1], [1, 0], [3, 1]]),
        "restore": np.stack(restore * 2),
    }
    return cache, training


def _run(cache, training):
    return fit._fit(cache, training, n=6, replay_rows=3)


def _unit(x):
    length = np.sqrt((x * x).sum(-1, keepdims=True))
    return x / np.where(length == 0, 1, length)


def _ridge(x, y, weight=1.0):
    return np.linalg.solve(
        weight * (x.T @ x) + 0.1 * np.eye(x.shape[1]), weight * (x.T @ y)
    )


class CleatFit(unittest.TestCase):
    def test_paired_training_and_alternatives(self):
        cache, training = _fixture()
        predictions, raw, proof = _run(cache, training)
        self.assertTrue(all(proof.values()))
        self.assertEqual(len(proof), 6)
        self.assertTrue(all(x.dtype == np.float64 for x in raw.values()))
        self.assertEqual(set(predictions), set(fit.ARMS))
        self.assertEqual(len(predictions), 18)
        y = np.array([1, -1, -1, -1, -1, -1])
        np.testing.assert_array_equal(raw["trainLabels"], y)
        bank = (cache["m"] < 0).astype(int)
        chosen = cache["chosen"]
        expected = {}
        for name in ("internal", "output", "branch"):
            table = _unit(cache[name])
            main, alt = table[bank, chosen], table[1 - bank, chosen]
            beta = _ridge(np.vstack([main[:6], alt[:6]]), np.r_[y, -y], 0.5)
            np.testing.assert_allclose(raw["coef_" + name], beta, atol=1e-12)
            expected[name] = main[6:] @ beta, alt[6:] @ beta
            if name == "internal":
                expected["reversed"] = expected[name][::-1]
                wrong = cache["other"][6:]
                expected["inverted"] = (
                    table[bank[6:], wrong] @ beta,
                    table[1 - bank[6:], wrong] @ beta,
                )
                difference = ((main[6:] - alt[6:]) @ beta) / 2
                expected["diff"] = difference, -difference
                single = _ridge(main[:6], y)
                expected["single"] = main[6:] @ single, alt[6:] @ single
                positive = table[0, chosen]
                fixed = positive[6:] @ _ridge(positive[:6], y)
                expected["unsigned"] = fixed, fixed

        for name, (score, flip) in expected.items():
            idx = fit.ARMS.index(name)
            np.testing.assert_allclose(raw["scores"][idx], score, atol=1e-12)
            np.testing.assert_allclose(raw["flipScores"][idx], flip, atol=1e-12)
        for name in ("reversed", "inverted", "diff"):
            np.testing.assert_array_equal(raw["coef_" + name], raw["coef_internal"])
        np.testing.assert_allclose(
            raw["restoreScores"],
            np.stack([v[:3] for v in expected["internal"]] * 2),
            atol=1e-12,
        )
        for j, name in enumerate(fit.ARMS):
            pred = predictions[name]
            self.assertEqual(pred["prior"], "011100")
            self.assertEqual(pred["role"], "110001")
            self.assertEqual(pred["weak"], "011011")
            self.assertEqual(
                pred["bits"], "".join(str(int(s > 0)) for s in raw["scores"][j])
            )
            self.assertEqual(
                pred["flip"], "".join(str(int(s > 0)) for s in raw["flipScores"][j])
            )
            ask = "".join(
                "1" if weak == "1" and bit != flip else "0"
                for weak, bit, flip in zip(
                    pred["weak"], pred["bits"], pred["flip"], strict=True
                )
            )
            self.assertEqual(pred["ask"], ask)

    def test_direct_transfers_and_kernel_signs(self):
        cache, training = _fixture()
        _, raw, _ = _run(cache, training)
        y = raw["trainLabels"]
        m, chosen = cache["m"], cache["chosen"]
        canonical = y * m[:6]
        gram = np.zeros((12, 6))

        def check(name, score, flip):
            i = fit.ARMS.index(name)
            np.testing.assert_allclose(raw["scores"][i], score, atol=1e-12)
            np.testing.assert_allclose(raw["flipScores"][i], flip, atol=1e-12)

        for name in ("direct2", "direct4", "lexical", "channel"):
            table = _unit(cache["zero" if name == "direct4" else name])
            x = table[chosen]
            gram += x @ x[:6].T / 4
            beta = _ridge(x[:6], canonical)
            score = (x[6:] @ beta) * m[6:]
            check(name, score, -score)
            if name == "direct4":
                zero = x[6:] @ _ridge(x[:6], y)
                check("zero", zero, zero)
                marginal = np.where(cache["role"] == 0, chosen, cache["other"])
                for arm, indices in (
                    ("front", cache["front"]),
                    ("back", cache["back"]),
                    ("marginal", marginal),
                ):
                    score = (table[indices[6:]] @ beta) * m[6:]
                    check(arm, score, -score)
                    np.testing.assert_array_equal(
                        raw["coef_" + arm], raw["coef_direct4"]
                    )
        h = (gram + gram**2) / 2
        score = m[6:] * (h[6:] @ np.linalg.solve(h[:6] + 0.1 * np.eye(6), canonical))
        check("interaction", score, -score)
        same = m[:, None] == m[None, :6]
        coef = np.linalg.solve(h[:6] * same[:6] + 0.1 * np.eye(6), y)
        check("quadratic", (h[6:] * same[6:]) @ coef, (h[6:] * ~same[6:]) @ coef)

    def test_replay_and_schema_guards(self):
        cache, training = _fixture()
        cache["restore"][2, 0, 1] = -0.0
        self.assertFalse(_run(cache, training)[2]["restoredRead"])
        with self.assertRaises(ValueError):
            fit.fit(cache, training)
        for key, bad in (
            ("chosen", 6),
            ("back", -1),
            ("m", 0),
            ("weak", 2),
            ("role", -1),
        ):
            cache, training = _fixture()
            cache[key][0] = bad
            with self.assertRaises(ValueError):
                _run(cache, training)
        cache, training = _fixture()
        cache["output"][1, 1, 0] = np.nan
        with self.assertRaises(ArithmeticError):
            _run(cache, training)
