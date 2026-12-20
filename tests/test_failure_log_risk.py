"""Synthetic diagnostics only. No saved prompts, messages or model results."""

import unittest

import numpy as np
import rtm_failure_log_ceiling as ceiling
import rtm_failure_log_risk as model


class TestFailureRisk(unittest.TestCase):
    def test_ideal_blind_and_uninformative_provenance(self):
        summary, reference = ceiling.bounds()
        ideal = model.assess([0, 1], 0.25)
        blind = model.assess([0.5, 0.5], 0.25)
        for name, result in (("informed", ideal), ("blind", blind)):
            self.assertEqual(result["risk"].shape, ())
            self.assertEqual(result["rates"].shape, (3,))
            self.assertEqual(result["cost"].shape, (2800,))
            self.assertEqual(result["actions"].shape, (2, 2800))
            self.assertEqual(result["actions"].dtype, np.uint8)
            self.assertAlmostEqual(float(result["risk"]), summary[name], delta=1e-12)
            np.testing.assert_allclose(
                result["cost"], reference[name], rtol=0, atol=1e-12
            )
        np.testing.assert_array_equal(ideal["actions"], reference["actions"].T)
        np.testing.assert_array_equal(*blind["actions"])
        null = model.assess([[0, 1], [0.5, 0.5]], 0.5)
        # Even in the null world the policy still assumes 75% provenance accuracy.
        np.testing.assert_array_equal(null["actions"][0], ideal["actions"])
        np.testing.assert_array_equal(null["actions"][1], blind["actions"])
        np.testing.assert_allclose(
            null["cost"][1], reference["null"], atol=1e-12, rtol=0
        )
        self.assertGreater(null["risk"][0], null["risk"][1])

    def test_weighted_decisions_with_unequal_message_frequencies(self):
        values = np.array([0.18, 0.63])
        _, _, mass, base = ceiling.population()
        for error in (0.25, 0.5):
            result = model.assess(values, error)
            expected_cost = np.zeros(len(mass))
            expected_rates = np.zeros(3)
            for meaning, p in enumerate(values):
                truth = base * np.where(
                    ceiling.task.PAIRS[:, 0] == meaning, 1 - error, error
                )
                chance = truth.sum(-1)
                given = truth / chance[:, None]
                proposal = base * [0.75 - p / 2, 0.25 + p / 2, 0.25 + p / 2]
                proposal /= proposal.sum(-1, keepdims=True)
                # Score all actions, then choose with the proposal only.
                risk = ceiling.task.law.prev.risk
                subjective = risk(proposal, proposal)
                actions = (
                    subjective <= subjective.min(-1, keepdims=True) + 1e-12
                ).argmax(-1)
                np.testing.assert_array_equal(result["actions"][meaning], actions)
                expected_cost += (
                    chance * risk(given, proposal)[np.arange(len(mass)), actions]
                )
                expected_rates += np.bincount(
                    actions, weights=mass * chance, minlength=3
                )
            np.testing.assert_allclose(
                result["rates"], expected_rates, atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                result["cost"], expected_cost, atol=1e-12, rtol=0
            )
            self.assertAlmostEqual(
                float(result["risk"]), mass @ expected_cost, delta=1e-12
            )

    def test_batch_axes_and_independent_meanings(self):
        values = np.random.default_rng(811).random((3, 12, 2))
        values[0, 0] = [0.4, 0.1]
        values[-1, -1] = [0.4, 1.0]
        results = model.assess(values, 0.25)
        self.assertEqual(results["risk"].shape, (3, 12))
        self.assertEqual(results["rates"].shape, (3, 12, 3))
        self.assertEqual(results["actions"].shape, (3, 12, 2, 2800))
        self.assertEqual(results["cost"].shape, (3, 12, 2800))
        np.testing.assert_array_equal(
            results["actions"][0, 0, 0], results["actions"][-1, -1, 0]
        )
        for index in ((0, 0), (2, 7), (2, 11)):
            single = model.assess(values[index], 0.25)
            for key in single:
                np.testing.assert_allclose(
                    results[key][index], single[key], atol=1e-12, rtol=0
                )

    def test_invalid_probabilities(self):
        for x in (0, [0], [0, 1, 0], [-0.1, 0.1], [0, 1.1], [0.5, np.nan]):
            with self.assertRaises(ValueError):
                model.assess(x, 0.25)
        with self.assertRaises(ValueError):
            model.assess([0.5, 0.5], 0.2)


class TestMessageFeatures(unittest.TestCase):
    def test_overlapping_unpadded_trigrams(self):
        messages = np.tile(["aaaaA", "aaa"], (8, 1))
        messages[1] = ["AAA", "aaA"]
        messages[2] = ["가나다라", "가나다"]
        x = model.char_features(messages)
        self.assertEqual(x.shape, (8, 2, 5))
        np.testing.assert_allclose(np.linalg.norm(x, axis=2), 1)
        self.assertAlmostEqual(x[0, 0] @ x[0, 1], 2 / np.sqrt(5))
        self.assertAlmostEqual(x[0, 0] @ x[1, 1], 1 / np.sqrt(5))
        self.assertEqual(x[0, 1] @ x[1, 0], 0)
        self.assertAlmostEqual(x[2, 0] @ x[2, 1], 1 / np.sqrt(2))

    def test_raw_development_means_and_cosine_for_scoring(self):
        x = np.zeros((8, 2, 2))
        x[:, 0] = [1, 0]
        x[:, 1] = [0, 1]
        x[1:4, 0] = [0, 0.25]
        x[4:, 0] = [0.1, 0]
        x[4:, 1] = [0, 0.3]
        # Raw mean direction of class 0 is (0.8,0.6); class 1 is (0,1).
        p = model.centroid(x)
        self.assertEqual(p.shape, (8, 2))
        self.assertAlmostEqual(p[4, 0], 1 / (1 + np.exp(8)))
        self.assertAlmostEqual(p[4, 1], 1 / (1 + np.exp(-4)))
        np.testing.assert_allclose(p[0], p[4], atol=1e-14)
        x[5:] *= -1
        np.testing.assert_array_equal(model.centroid(x)[:5], p[:5])

    def test_invalid_shapes_or_missing_directions(self):
        with self.assertRaises(ValueError):
            model.char_features(np.full((8, 2), "ab"))
        with self.assertRaises(ValueError):
            model.char_features(np.ones((8, 2)))
        for x in (np.ones((8, 3, 4)), np.zeros((8, 2, 3)), np.full((8, 2, 1), np.inf)):
            with self.assertRaises(ValueError):
                model.centroid(x)
