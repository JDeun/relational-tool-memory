import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_reliability as m


class Reliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = json.loads(m.source.ref.DEST.read_text())
        cls.mass, cls.target = m.truth(cls.parent)
        with np.load(m.source.DEST) as f:
            cls.raw = m.run.read.orient(f["x"]).numpy()

    def test_direct_inputs(self):
        x = m.grid(m.direct(self.raw))
        self.assertEqual(x.shape, (3, m.run.N, 4, 8, 15))
        np.testing.assert_array_equal(x[:, 0], np.broadcast_to(x[0, 0], x[:, 0].shape))
        np.testing.assert_array_equal(x[:, :, 0, :, 1:], 0.0)
        np.testing.assert_array_equal(x[:, :, 1:, :, 0], 0.0)
        i = m.source.KEYS.index((1, 8, 5))
        g = np.array([1, 5 / 16, 3 / 16, 1, 5 / 16, 3 / 16, 1 / 64])
        np.testing.assert_array_equal(x[0, i, 1, 1, 8:], g)
        np.testing.assert_array_equal(x[0, i, 1, 0, 1:8], g)
        np.testing.assert_array_equal(x[:, :, 0, ::2], x[:, :, 0, 1::2])

    def test_clean_training_and_transfer(self):
        x = m.grid(m.direct(self.raw))
        h = m.train(x, self.mass, self.target)
        mass, target = self.mass.copy(), self.target.copy()
        mass[~m.TRAIN] = 0
        target[~m.TRAIN] = 1
        x[:, ~m.TRAIN] = 1e4
        x[:, :, 2:] = 9.1
        self.assertEqual(h, m.train(x, mass, target))
        self.assertFalse(np.isin(m.N[m.TRAIN], m.source.TEST).any())

    def test_count_and_switch_controls_change_only_registered_quantities(self):
        x = m.grid(self.raw)
        self.assertEqual(
            np.unique(np.nonzero(x != x[:, m.BASE_COUNT])[-1]).tolist(), [12, 13]
        )
        self.assertEqual(
            np.unique(np.nonzero(x != x[:, m.BASE_SWITCH])[-1]).tolist(), [14]
        )
        np.testing.assert_array_equal(m.D[m.BASE_COUNT], m.D)
        np.testing.assert_array_equal(m.N[m.BASE_SWITCH], m.N)

    def test_exact_forecast_has_no_missed_or_false_flips(self):
        first = np.where(m.source.BITS[:, 0] == m.source.BITS[:, 1], 0.8, 0.2)
        t = self.target
        stages = np.stack(
            [np.broadcast_to(first, t.shape), t, t[:, np.arange(8) ^ 1], t], 1
        )
        p = np.broadcast_to(stages, (len(m.ARMS), 5, 3, *stages.shape))
        doc = m.evaluate(p, self.mass, t, self.parent)
        self.assertTrue(doc["transition"])
        self.assertFalse(doc["history"])
        self.assertFalse(doc["pass"])
        for row in doc["cells"]:
            o = row["scores"]["hidden"]
            self.assertAlmostEqual(o["brier"][1], row["reference"]["bayes"], places=13)
            self.assertEqual(o["falseMass"] + o["missedMass"], 0.0)
