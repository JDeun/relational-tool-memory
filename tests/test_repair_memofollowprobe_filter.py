"""Synthetic checks of action-aware queries and blocked exact feedback."""

import unittest

import numpy as np
from rtm_repair_memofollowprobe_filter import _choices, infer
from rtm_repair_memolinkfeedback_filter import infer as feedback
from test_repair_memolinkexpand_filter import BITS, best, outcomes

_SOURCE = np.column_stack((BITS, BITS[:, 2:4]))


def _enumerate(prob, rule, table, source):
    mass = np.outer(prob, rule).ravel()
    scores = np.full((2, 7), -1.0)
    predictions = {}
    for q in (0, 1, 4, 5, 6):
        scores[:, q] = 0
        for answer in (0, 1):
            branch = mass * (_SOURCE[:, q] == answer)
            state = outcomes(branch)
            action = state @ table.T
            binary = np.maximum(action, branch.sum() - action)
            gain = np.stack((state.max(1), binary.mean(1)))
            scores[:, q] += (gain[:, 0] + gain[:, 1:].mean(1)) / 2
            if source[q] == answer:
                predictions[q] = action / branch.sum() > 0.5 + 1e-12
    choices = [best(x) for x in scores]
    return choices, np.stack([predictions[q] for q in choices], axis=2)


class TestProbeFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(633)
        cls.prob = rng.dirichlet(np.ones(4), size=8192)
        cls.prob[:8] = 0.25
        cls.count = rng.integers(9, size=8192)
        cls.calibration = rng.integers(2, size=(8192, 4, 2))
        cls.calibration[::3, :, 1] = cls.calibration[::3, :, 0]
        cls.source = _SOURCE[np.arange(8192) % 32].copy()
        cls.source[:, 2:4] ^= rng.integers(2, size=(8192, 2))
        cls.table = rng.integers(2, size=(2, 128, 2, 4, 23), dtype=bool)
        cls.table[..., 0] = False
        cls.table[..., 1] = True
        cls.index = rng.permutation(8192) % 128
        cls.args = (
            cls.prob,
            cls.count,
            cls.calibration,
            cls.source[:, 2:4],
            cls.table,
            cls.index,
        )
        cls.calls = []

        def reveal(choice):
            cls.calls.append(choice.copy())
            return cls.source[np.arange(8192)[:, None, None], choice]

        cls.x = infer(*cls.args, reveal)

    def test_budget_and_ties(self):
        x = self.x
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(x["prediction"].shape, (2, 8192, 4, 2, 2, 23))
        np.testing.assert_array_equal(self.calls[0], x["choice"])
        np.testing.assert_array_equal(x["choice"][..., 1, :2], 0)
        np.testing.assert_array_equal(x["prediction"][..., 0], False)
        np.testing.assert_array_equal(x["prediction"][..., 1], True)
        np.testing.assert_allclose(x["rule"].sum(1), 1, atol=1e-12, rtol=0)
        self.assertTrue(np.any(x["choice"][:, :, 0] != x["choice"][:, :, 1]))

    def test_separate_world_enumeration(self):
        x = self.x
        for i in (0, 1, 5, 17, 67, 255, 256, 2317, 8191):
            for model in range(2):
                for decoder in (0, 2, 5, 8, 12, 22):
                    choices, predictions = _enumerate(
                        self.prob[i],
                        x["rule"][i],
                        self.table[model, self.index[i], :, :, decoder],
                        self.source[i],
                    )
                    np.testing.assert_array_equal(
                        x["choice"][model, i, :, decoder], choices
                    )
                    np.testing.assert_array_equal(
                        x["prediction"][model, i, ..., decoder], predictions
                    )

    def test_generic_matches_paired_report_policy(self):
        def reply(t, step, q):
            return np.take_along_axis(self.source[t::256], q, axis=1)

        ref = feedback(self.prob, self.count, self.calibration, reply)
        wanted = ref["probe"][:, 1, 2]
        actual = self.x["choice"][:, :, 0]
        np.testing.assert_array_equal(
            actual, np.broadcast_to(wanted[None, :, None], actual.shape)
        )
        # Checking a state bit leaves the current rule distribution unchanged.
        rows = wanted < 2
        self.assertTrue(rows.any())
        np.testing.assert_allclose(
            self.x["rule"][rows], ref["posterior"][rows, 1], rtol=0, atol=1e-12
        )

    def test_exact_replies_and_later_reports_cannot_leak(self):
        x = self.x
        altered = infer(*self.args, lambda q: 1 - x["answer"])
        for k in ("choice", "rule"):
            np.testing.assert_array_equal(altered[k], x[k])
        self.assertTrue((x["prediction"] != altered["prediction"]).any())
        args = list(self.args)
        reports = args[3].copy()
        reports[128:256] ^= 1
        args[3] = reports
        altered = infer(*args, lambda q: self.source[np.arange(8192)[:, None, None], q])
        fixed = np.ones(8192, bool)
        fixed[128:256] = False
        np.testing.assert_array_equal(altered["rule"][fixed], x["rule"][fixed])
        for k in ("prediction", "choice", "answer"):
            np.testing.assert_array_equal(altered[k][:, fixed], x[k][:, fixed])

    def test_strict_conditional_threshold(self):
        # State-bit probes do not change the prospective rule. At S=1, a
        # decoder accepting T=1 or 3 (pattern 10) reads the first solo bit.
        rules = np.zeros((8192, 8))
        rules[:, 4] = 0.5
        rules[:3, 4] += [0, 0.5e-12, 2e-12]
        rules[:, 0] = 1 - rules[:, 4]
        patterns = np.full((2, 8192, 2, 23), 10, int)
        _, decision, _ = _choices(self.prob, rules, patterns)
        np.testing.assert_array_equal(decision[:3, 0, 0, 10, 1], [False, False, True])

    def test_reject_extra_evidence(self):
        args = list(self.args)
        args[3] = self.source[:, 2:5]
        with self.assertRaises(ValueError):
            infer(*args, None)
