"""Dual-read split, ablations, probability limits, and receipt tests."""

import unittest

import numpy as np
import rtm_repair_dual_audit as audit
import rtm_repair_dual_run as run
from rtm_repair_dual_verify import features, primal, success

score = audit.score
data = audit.data


class TestDual(unittest.TestCase):
    def test_train_only_ridge(self):
        rng = np.random.default_rng(1735)
        x = rng.normal(size=(15, 19))
        t = rng.normal(size=(5, 19))
        y = rng.integers(0, 2, 15)
        z = run.ridge(x, t, y)
        np.testing.assert_allclose(z, primal(x, t, y), atol=1e-10)
        np.testing.assert_allclose(z[:1], run.ridge(x, t[:1], y), atol=1e-10)
        np.testing.assert_allclose(z, run.ridge(x + 10, t + 10, y), atol=1e-10)
        with self.assertRaises(ValueError):
            run.ridge(np.ones_like(x), t, y)

    def test_deferred_question_swap_and_independence(self):
        rng = np.random.default_rng(6347)
        a = {"family": np.arange(48) % 6}
        v = {"mlpInput": rng.normal(size=(288, 8)), "logits": rng.normal(size=(288, 2))}
        baseline, original = features(a, v, False)
        edited = {k: val.copy() for k, val in v.items()}
        for val in edited.values():
            val[144:146] = val[:2]
        x, d = features(a, edited, False)
        np.testing.assert_allclose(x[0, :, 1::2], 0, atol=1e-12)
        np.testing.assert_array_equal(x[1:], baseline[1:])
        np.testing.assert_array_equal(x[0, :, ::2], baseline[0, :, ::2])
        np.testing.assert_array_equal(d[0], 0)
        np.testing.assert_array_equal(d[1:], original[1:])

    def test_which_bit_is_reliable(self):
        law = np.zeros((64, 2))
        law[0, 1] = 1.0
        cases = np.array(list(np.ndindex(2, 2)))
        topics = np.arange(48) % 2
        choices = np.broadcast_to(
            topics[:, None, None] ^ cases[None, :, 0, None], (48, 4, 64)
        )
        rates = np.array([[0.7, 0.22, 0.022], [0.7, 0.22, 0.209]])
        np.testing.assert_allclose(success(choices, topics, cases, law, rates), 0.78)
        np.testing.assert_allclose(
            success(1 - choices, topics, cases, law, rates), 0.30
        )
        np.testing.assert_allclose(
            success(choices, topics, cases, law[:, ::-1], rates), 0.54
        )

    def test_calls_and_option_order(self):
        for f, j in np.ndindex(6, 2):
            inputs = []
            for stage in ("past", "probe", "target"):
                before, after = [data.tools.call(f, j, mode, stage) for mode in (0, 1)]
                self.assertEqual(before[0], after[0])
                self.assertNotEqual(before[1], after[1])
                inputs.append(before[0])
            self.assertEqual(len(set(inputs)), 3)
        for pair in data.language.PAIRS:
            for k, notes in enumerate(pair):
                for note in notes:
                    self.assertEqual(
                        any("가" <= ch <= "힣" for ch in note), bool(k % 2)
                    )

    def test_each_gate_independent(self):
        shape = (2, 2, 13)
        mean = np.full(shape, 0.5)
        mean[:, :, 0] = 0.53
        hits = np.full((*shape, 2), 15)
        pairs = np.full(shape, 6)
        pairs[:, :, 0] = 7
        by = np.repeat(mean[..., None], 6, -1)
        self.assertTrue(score.gates(mean, hits, pairs, by).all())
        hits[0, 0, 0, 1] -= 2
        by[0, 1, 11, 2] += 0.06
        mean[1, 0, 4] = 0.53
        mean[1, 1, 10] = 0.53
        gates = score.gates(mean, hits, pairs, by)
        self.assertFalse(gates[0, 0, 5])
        self.assertFalse(gates[0, 1, 7])
        self.assertFalse(gates[1, 0, 1])
        self.assertFalse(gates[1, 1, 6])
