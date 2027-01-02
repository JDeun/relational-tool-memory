"""Exact subset checks for source error placement and synthetic trust routing."""

import unittest
from itertools import combinations

import numpy as np
import rtm_repair_memodayvalvebound_score as score


def fixture():
    p = np.arange(64)
    source = p % 2
    choice = np.zeros(64, dtype=np.int64)
    reports = np.tile([[0, 0], [1, 1], [1, 0], [0, 1]], (64, 1, 1))
    target = reports[p, :, source]
    truth = {"source": source, "truth": reports, "target": target}
    pred = np.zeros((2, 64, 10, 2, 4), dtype=np.int64)
    pred[:, :, 0] = target[:, None]
    pred[:, :, 4] = 1 - target[:, None]
    pred[:, :, 5] = target[:, None] ^ (source[:, None, None] != np.arange(2)[:, None])
    lock = {
        "confidence": np.where(source, 0.6, 2 / 3),
        "apply": 1 - source,
        "uniform": np.array(0.5),
    }

    def panel():
        wall = np.full((5, 64, 4), 10.0)
        wall[1, ::2] = 20
        wall[2, 1::2] = 30
        answers = pred[0, :, :, 0].transpose(1, 0, 2)[[0, 2, 5, 6, 4]]
        return {"timedPred": answers, "wallMs": wall}

    return lock, pred, choice, truth, [panel(), panel()]


class ValveBoundTests(unittest.TestCase):
    def test_enumerate_every_subset_of_six_policies(self):
        correct = np.array([1, 2, -2, 1, 4, -1])
        wrong = np.array([1, -1, -2, 0, -4, 3])
        out = score.bounds(correct, wrong)
        for k in range(7):
            outcomes = []
            for subset in combinations(range(6), k):
                outcomes.append(
                    sum(correct[i] if i in subset else wrong[i] for i in range(6))
                )
            self.assertEqual(out["minimum"][k], min(outcomes))
            self.assertEqual(out["maximum"][k], max(outcomes))
            self.assertAlmostEqual(out["expected"][k], np.mean(outcomes))

    def test_threshold_must_last_and_reach_one_hit(self):
        correct = np.array([[2, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [2, 2, 2, 2]])
        wrong = np.array([[0, 0, 0, 0], [0, 2, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]])
        out = score.bounds(correct, wrong)
        np.testing.assert_array_equal(out["expected"][0], [0, 0.5, 1, 1.5, 2])
        np.testing.assert_array_equal(out["expectedK"], [2, 0, 5, 0])
        np.testing.assert_array_equal(out["worstK"], [4, 4, 5, 0])

    def test_observed_choice_and_uniform_source_accuracy(self):
        result = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        self.assertEqual(result["correctSources"], 32)
        eq(result["expected"][0, 0], 4 * np.arange(65) - 128)
        eq(result["expectedK"][0], [33, 65, 33, 1])
        eq(result["worstK"], result["expectedK"])
        eq(result["actual"][1], [0, -128, 0, 128])
        eq(result["delta"][0], [0.25, -0.25, 0.25, 0.75])
        eq(result["ci"][..., 0], result["delta"])
        eq(result["ci"][..., 1], result["delta"])
        eq(result["passed"][0], [True, False, True, True])
        eq(result["strong"], result["passed"])

    def test_routing_uses_policy_times_and_fixed_uniform_marginals(self):
        out = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        eq(out["hits"][0], [192, 128, 128, 128])
        eq(out["timedHits"], out["hits"])
        eq(out["drift"], 0)
        eq(out["wallMs"][1], [2560, 4480, 5120, 3840])
        eq(out["goodput"], 1000 * out["timedHits"] / out["wallMs"])
        eq(out["adaptiveDelta"], 0.25)
        eq(out["adaptiveCI"], 0.25)
        eq(out["adaptivePass"], True)
        args = fixture()
        args[4][0]["timedPred"][2, 0, 0] ^= 1
        args[4][1]["timedPred"][1, 0, 0] ^= 1
        out = score.summarize(*args)
        eq(out["drift"], [[1, 0], [0, 1]])
        eq(out["timedHits"][0], [191, 127.5, 127, 128])
        eq(out["timedHits"][1], [192, 127.5, 128, 127])
        eq(out["adaptivePass"], True)

    def test_six_expected_hits_and_a_worst_case_failure(self):
        lock, pred, choice, truth, raw = fixture()
        pred[:, :, 2] = pred[:, :, 5]
        pred[0, :16:2, 2, 0, 0] ^= 1
        pred[1, :14:2, 2, 0, 0] ^= 1
        result = score.summarize(lock, pred, choice, truth, raw)
        np.testing.assert_array_equal(result["expected"][:, 0, 48], [6, 5.25])
        np.testing.assert_array_equal(result["passed"][:, 0], [True, False])
        np.testing.assert_array_equal(result["strong"][:, 0], False)
        np.testing.assert_array_equal(result["worstK"][:, 0], [57, 58])

    def test_adaptive_ties_and_malformed_inputs(self):
        args = fixture()
        args[0].update(
            confidence=np.full(64, 0.75), apply=np.ones(64, dtype=np.int64), uniform=1.0
        )
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["adaptivePass"], False)
        args[0]["uniform"] = 0.5
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[0]["confidence"][0] = 0.5
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[4][1]["wallMs"][1, 2, 3] = 0
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
