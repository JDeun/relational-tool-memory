"""Example replay, group exclusion, gate ties and local correction on synthetic states."""

import unittest

import numpy as np
import rtm_repair_casetransfer_verify as audit
from rtm_repair_roletrust_policy import fit
from test_repair_casewrite_verify import fixture, synthetic


def captures(old, new, seed):
    train, _ = synthetic(old, seed)
    test, _ = synthetic(new, seed)
    # Keep the bank fixed while changing test logits and adding the two local stages.
    test["logits"] = np.random.default_rng(seed + 1).normal(size=(5, 64, 2, 2))
    test["logits"][4] = test["logits"][2]
    idx = np.where(new["index"][:, 0] == 3, 3, 2)
    for name in ("logits", "score", "delta"):
        x = test[name]
        local = x[idx, np.arange(64)]
        test[name] = np.concatenate([x, local[None], x[2:3]])
    return train, test


class TransferAudit(unittest.TestCase):
    def setUp(self):
        self.old, _ = fixture()
        self.data = audit.src.panel(self.old)
        self.index = self.data["index"]
        self.lex = audit.lexical(self.data["prompt"][:, 0])
        self.old_lex = audit.lexical(self.old["prompt"][:, 0])
        self.train, self.test = captures(self.old, self.data, 27)

    def predict(self, train, test, model=0):
        return audit.decisions(
            train,
            self.old["index"],
            self.old_lex,
            test,
            self.index[:, 0],
            self.lex,
            self.data["coef"][model],
        )

    def test_examples_and_exact_text(self):
        np.testing.assert_array_equal(audit.tickets(self.data, self.old), self.index)
        for key in ("prompt", "index", "example", "coef", "receipt", "inputs"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.tickets({**self.data, key: self.data[key][::-1]}, self.old)
        row = np.flatnonzero((self.index[:, 0] == 7) & (self.index[:, 1] == 1))[0]
        self.data["example"][row, 1] = self.data["example"][row, 0]
        with self.assertRaisesRegex(ValueError, "output"):
            audit.tickets(self.data, self.old)

    def test_regression_and_gates(self):
        choices, gate, _ = self.predict(self.train, self.test)
        old = self.old["index"]
        signs = np.array([1, -1])
        a, b, y, *_ = self.train["logits"] @ signs @ signs
        s = self.train["score"][2]
        lex = self.old_lex
        designs = [
            (y, lex, s),
            (a, lex),
            (a, lex, s),
            (a, lex, s, a * abs(s), s * abs(a)),
            (-b, lex, s),
        ]
        for g in range(8):
            keep = old[:, 0] != g
            target = 1 - 2 * old[keep, 2]
            beta = []
            for cols in designs:
                x = np.column_stack(cols)[keep]
                beta.append(fit(x, target))
                np.testing.assert_allclose(audit.solve(x, target), beta[-1], atol=1e-12)
            expected = np.zeros((2, 3))
            for mode in (0, 1):
                signed = s * (1 - 2 * mode)
                active = self.train["logits"][2 + mode] @ signs @ signs
                for j, cols in enumerate(
                    ((active, lex, signed), (a, lex), (a, lex, signed))
                ):
                    output = audit.vote(np.column_stack(cols)[keep] @ beta[j])
                    expected[mode, j] = np.where(
                        output == 0, 0.5, output == target
                    ).mean()
            for k, p in enumerate((0, 0.1, 0.3, 0.5, 1.0)):
                avg = (1 - p) * expected[0] + p * expected[1]
                np.testing.assert_array_equal(
                    gate[k, :, g], avg[[0, 2]] > avg[1] + 1e-12
                )
        # Changing the omitted group's training captures cannot affect its own fold.
        self.train["logits"][:, old[:, 0] == 4] *= -3
        self.train["score"][:, old[:, 0] == 4] *= -1
        altered, gates, _ = self.predict(self.train, self.test)
        use = self.index[:, 0] == 4
        np.testing.assert_array_equal(altered[..., use], choices[..., use])
        np.testing.assert_array_equal(gates[..., 4], gate[..., 4])

    def test_exact_gate_ties(self):
        target = 1 - 2 * self.old["index"][:, 2]
        # Every training reader predicts every side, so none must be bought.
        self.train["logits"][:] = 0
        self.train["logits"][:, :, 0, 0] = target
        self.train["score"][:] = target
        self.old_lex = target.astype(float)
        _, gate, _ = self.predict(self.train, self.test)
        self.assertFalse(gate.any())

    def test_local_and_restoration(self):
        _, _, primary = self.predict(self.train, self.test)

        def check():
            return audit.physical(
                self.test, self.index, self.old["historyIndex"], primary
            )

        self.assertTrue(check()[0])
        for g in (3, 6):
            i = np.flatnonzero(self.index[:, 0] == g)[0]
            self.test["logits"][5, i, 0, 0] += 0.003
            self.assertFalse(check()[0])
            self.test["logits"][5, i, 0, 0] -= 0.003
            primary[3, i] = 0
            self.assertFalse(check()[0])
            primary[3, i] = primary[int(g == 3), i]
        self.test["score"][5, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "local"):
            check()

    def test_profiles(self):
        choices = np.zeros((2, 2, 9, 64), int)
        target = 1 - 2 * self.index[:, 2]
        choices[:, 0, 0] = target
        choices[:, 1, 0] = -target
        choices[:, :, 8] = target
        gates = np.zeros((5, 2, 2, 8), bool)
        gates[:3, 0, 0] = True
        gates[0, 1, 0, 3] = True
        result = audit.expected(choices, gates, self.index)
        adaptive = result["adaptive"][1, 1]
        np.testing.assert_allclose(
            adaptive[:, 0, 0].mean(-1), [0.95, 0.86, 0.68, 0.5, 0.5]
        )
        np.testing.assert_allclose(
            adaptive[0, 1, 0], np.where(self.index[:, 0] == 3, 0.95, 0.5)
        )
        np.testing.assert_allclose(result["delta"], 0.45)
        np.testing.assert_allclose(result["leave"], 0.45)
        # Average the fixed strategies separately before choosing the best one.
        np.testing.assert_allclose(
            result["gateDelta"], [[0.09, 0], [-0.09675, 0]], atol=1e-12
        )

    def test_end_to_end(self):
        train2, raw2 = captures(self.old, self.data, 95)
        training, tests = [self.train, train2], [self.test, raw2]
        a, b, _ = self.predict(self.train, self.test)
        c, d, _ = self.predict(train2, raw2, 1)
        policy = {
            "choice": np.stack([a, c]),
            "gate": np.stack([b, d], axis=1),
            "passed": np.ones(2, bool),
        }
        score = audit.expected(policy["choice"], policy["gate"], self.index)

        def run():
            return audit.verify(self.data, self.old, training, tests, policy, score)

        result = run()
        self.assertEqual(result["checked"], 144000)
        self.assertEqual(result["adaptiveChecked"], 32000)
        self.assertEqual(result["gates"], 160)
        for key in (
            "choice",
            "gate",
            "rate",
            "adaptive",
            "delta",
            "gateDelta",
            "leave",
        ):
            arr = (policy if key in policy else score)[key]
            prior = arr.flat[0]
            arr.flat[0] = not prior if key == "gate" else prior + 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                run()
            arr.flat[0] = prior
        raw2["historyLogits"][0, 0, 0] += 1.0
        with self.assertRaisesRegex(ValueError, "historical"):
            run()
