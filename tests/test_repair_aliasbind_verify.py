"""Synthetic endpoint interventions, symmetric controls and ticket exclusions."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_aliasbind_verify as audit


def call(i, m, e, s):
    return 4 * i + s, 10 * i + 2 * s + (m ^ e if s else 0)


def fixture():
    index = np.array(list(np.ndindex(8, 2, 2, 2)))[
        np.random.default_rng(703607).permutation(64)
    ]
    prompts = []
    for group, lang, side, version in index:
        query = (audit.EN, audit.KO)[lang][group][side][version]
        tail = (
            f"요청: {query}\n어떤 작업을 요청했나요?\n답:"
            if lang
            else f"Request: {query}\nWhich operation was requested?\nAnswer:"
        )
        descriptions = audit.DESCRIPTIONS[group]
        prompts.append(
            [f"A. {a}\nB. {b}\n{tail}" for a, b in (descriptions, descriptions[::-1])]
        )
    outputs = np.array([call(*row)[1] for row in np.ndindex(8, 2, 2, 4)]).reshape(
        8, 2, 2, 4
    )
    return {
        "index": index,
        "prompt": np.array(prompts),
        "inputs": np.arange(32).reshape(8, 4),
        "outputs": outputs,
        "signal": np.tile([[0, 1, 1, 1], [0, -1, -1, -1]], (8, 1, 1)),
        "coef": np.array([[0.2, 1.8], [-0.5, 1.5]]),
    }


def capture(seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(3, 64, 2, 2))
    logits[0, 0] = 0
    logits[1, 1] = 0
    logits[2] = logits[0]
    delta = np.zeros((3, 64, 2))
    delta[1] = rng.uniform(0.01, 0.5, (64, 2))
    return {
        "logits": logits,
        "delta": delta,
        "tokens": np.full((64, 2), 64),
        "ordinaryFirst": np.arange(6),
        "ordinaryLast": np.arange(6),
        "ordinaryError": np.zeros(6),
    }


class AliasVerify(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(audit.tools, "call", side_effect=call))
        self.data = fixture()

    def test_ticket_and_probes(self):
        data = self.data
        np.testing.assert_array_equal(audit.tickets(data), data["index"])
        audit.replay(data)
        for key in ("index", "prompt"):
            with self.assertRaises(ValueError):
                audit.tickets({**data, key: data[key][::-1]})
        data["outputs"][3, 0, 1, 1] += 1
        with self.assertRaises(ValueError):
            audit.replay(data)

    def test_costs(self):
        metrics = audit.reference()
        for j, q in enumerate((0, 0.05, 0.30, 0.50, 1)):
            want = [0.1 + 0.8 * q, 0.0244 + 0.8 * q, 0.08, 0.0964 + 0.656 * q, 0.5]
            np.testing.assert_allclose(metrics["risk"][j], want, rtol=0, atol=1e-14)
            np.testing.assert_allclose(metrics["calls"][j], [0, 0.18, 1, 0.18, 0])
        np.testing.assert_allclose(metrics["joint"].sum(-1), 0.5)

    def test_decisions_and_symmetry(self):
        data = self.data
        raw = capture(5)
        choices, checks = audit.readers(raw, data["prompt"], data["coef"][0])
        np.testing.assert_array_equal(checks, 0)
        np.testing.assert_array_equal(choices[0, 0], choices[2, 0])
        np.testing.assert_array_equal(choices[0, 1], choices[3, 1])
        np.testing.assert_array_equal(choices[2:, 0], -choices[2:, 1])
        self.assertEqual(choices[0, 0, 0], 0)
        self.assertEqual(choices[0, 1, 1], 0)
        got, leave, identity = audit.expected(
            choices[None], data["index"], audit.reference()["joint"]
        )
        self.assertLess(identity.max(), 1e-14)
        np.testing.assert_allclose(got[:, :, :, 1], 0.5)
        np.testing.assert_allclose(got[:, 4, :, 0], 0.5)
        self.assertEqual(leave.shape, (8, 1, 3))
        raw["tokens"][1, 1] -= 1
        with self.assertRaises(ValueError):
            audit.readers(raw, data["prompt"], data["coef"][0])

    def test_tampering(self):
        data = self.data
        captures = [capture(4), capture(22)]
        coef = np.zeros((2, 7, 4))
        coef[:, 3, 2:] = data["coef"]
        choices = np.stack(
            [
                audit.readers(raw, data["prompt"], w)[0]
                for raw, w in zip(captures, data["coef"], strict=True)
            ]
        )
        policy = {"choice": choices, "passed": np.ones(2, bool)}
        score = audit.reference()
        score["rate"], score["leave"], _ = audit.expected(
            choices, data["index"], score["joint"]
        )

        def run():
            return audit.verify(data, coef, captures, policy, score)

        self.assertEqual(run()["checked"], 5 * 5 * 2 * 7 * 64)
        for field in ("choice", "leave", "rate", "risk", "joint"):
            x = policy[field] if field in policy else score[field]
            saved = x.flat[0]
            x.flat[0] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                run()
            x.flat[0] = saved
        captures[1]["ordinaryError"][3] = 0.003
        with self.assertRaises(ValueError):
            run()
