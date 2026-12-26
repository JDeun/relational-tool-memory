import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_sample as m


class FiniteSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = json.loads(m.source.ref.DEST.read_text())
        cls.tables = m.distributions(cls.parent)

    def test_joint_training_distribution(self):
        source = {
            "stable": {str(n): self.parent["stable"][str(n)] for n in m.source.TRAIN}
        }
        tables = m.distributions(source)
        probs = np.concatenate(tables)
        mass, success = m.s.training(source)
        self.assertEqual(probs.shape, (15, 2))
        np.testing.assert_allclose(probs.sum(1) / 4, mass, atol=1e-15)
        np.testing.assert_allclose(probs[:, 1] / probs.sum(1), success, atol=1e-15)
        np.testing.assert_allclose(tables[0], [[0.3, 0.7]])

    def test_rng_order_and_length_mass(self):
        first = m.draw(self.tables, 128, 0)
        rng = np.random.default_rng([5615, 128, 0])
        np.testing.assert_array_equal(
            first,
            np.concatenate(
                [rng.multinomial(128, t.ravel()).reshape(-1, 2) for t in self.tables]
            ),
        )
        self.assertFalse(np.array_equal(first, m.draw(self.tables, 128, 1)))
        w, _ = m.supervision(first)
        for n in m.source.TRAIN:
            self.assertAlmostEqual(w[m.base.N[m.s.TRAIN] == n].sum(), 0.25)
        self.assertEqual(int(first.sum()), 512)
        first[-1, 1] += 1
        with self.assertRaises(ValueError):
            m.supervision(first)

    def test_smoothing_empty_and_clipping(self):
        x = np.zeros((15, 2), int)
        x[[0, 1], 0] = 128
        x[[3, 6], 1] = 128
        w, y = m.supervision(x)
        np.testing.assert_array_equal(w[x.sum(1) == 0], 0.0)
        np.testing.assert_array_equal(y[x.sum(1) == 0], 0.7)
        self.assertEqual(y[0], 0.501)
        self.assertEqual(y[3], 0.899)

    def test_joint_pass_threshold(self):
        scores = np.zeros((64, 4, 8, len(m.FIELDS)))
        flags = np.zeros((64, 5), bool)
        flags[:60, :3] = True
        flags[:59, 3:] = True
        doc = m.summarize(scores, flags)
        self.assertTrue(doc["sampleReliable"])
        self.assertFalse(doc["pass"])
        flags[59, 3:] = True
        self.assertTrue(m.summarize(scores, flags)["pass"])
