"""Synthetic checks for the R9500 relevance audit."""

import unittest

import numpy as np
import rtm_repair_memodayfocuspair_data as panel
import rtm_repair_memodaytailgate_verify as audit
from rtm_repair_memodaytailgate_policy import choose


class GateAudit(unittest.TestCase):
    def test_scalar_training_optimum_and_order(self):
        labels = panel.labels(panel.edges(926701))
        relevant = labels[..., 0] != labels[..., 1]
        x = np.stack([relevant, np.zeros_like(relevant)])[..., None].astype(np.float32)
        beta = 128 / 128.1
        head = {
            "relevant_loc": np.full((2, 1), 0.5),
            "relevant_sd": np.full((2, 1), 0.5),
            "relevant_w": np.full((2, 1), beta),
            "relevant_bias": np.zeros(2),
        }
        pred = np.where(relevant, beta, -beta).reshape(16, 16)
        gradient, error = audit.certify(x, labels, head, x[::-1], pred)
        self.assertLess(gradient.max(), 1e-7)
        self.assertLess(error, 1e-9)
        with self.assertRaises(AssertionError):
            audit.certify(x, labels, head, x, -pred)
        head["relevant_w"][0, 0] *= -1
        with self.assertRaises(ValueError):
            audit.certify(x, labels, head, x, pred)

    def test_contrasts_ties_and_pass_through(self):
        rng = np.random.default_rng(11)
        scores = rng.normal(size=(10, 9, 16, 16))
        scores[2] = scores[2, 4]
        scores[0, 7, 0, 0] = scores[2, 4, 0, 0]
        gate = rng.normal(size=(16, 16)) > 0
        gate[0, 0] = True
        result = audit.reconstruct(scores, gate)
        np.testing.assert_array_equal(result, choose(scores, gate))
        self.assertEqual(result[0, 7, 0, 0], scores[6, 4, 0, 0])
        for arm in (0, 1, 2, 3, 4, 5, 9):
            np.testing.assert_array_equal(result[arm, 4], scores[6, 4])

    def test_conflict_oracle_obeys_the_source_and_stale_phase(self):
        facts = panel.labels(panel.edges(948201)).reshape(16, 16, 2)
        truth = np.ones((3, 2, 32))
        truth[:, 1] = -1
        ticks = np.zeros((3, 2, 3, 2, 4, 32), int)
        ticks[:, :, :, 0, 1] = 8
        ticks[1:, :, :, :, 1] = 8
        ticks[2, :, :, 0, 1] = 0
        scores = np.zeros((10, 9, 16, 16))
        scores[6, 4] = 2 * facts[..., 0] - 1
        scores[0, 8] = 2 * facts[..., 0] - 1
        scores[0, 0] = 2 * facts[..., 1] - 1
        actual = audit.oracle(scores, facts, truth, ticks)
        np.testing.assert_array_equal(actual, [[512, 512], [384, 384], [256, 256]])

    def test_gate_includes_ungated_comparisons_and_shared_floor(self):
        s = {
            "gain": np.full((2, 3, 2, 10), 8.0),
            "ci": np.ones((2, 3, 2, 10, 2)),
            "restored": np.asarray(True),
            "accuracy": np.array([0.60, 0.59]),
            "improved": np.array([True, False]),
            "superior": np.array([True, False]),
        }
        audit.checks(s)
        s["gain"][0, 0, 1, 9] = -1.01
        with self.assertRaises(AssertionError):
            audit.checks(s)
        s["superior"][0] = False
        audit.checks(s)
        s["ci"][0, 0, 0, 6, 0] = 0.0
        with self.assertRaises(AssertionError):
            audit.checks(s)


if __name__ == "__main__":
    unittest.main()
