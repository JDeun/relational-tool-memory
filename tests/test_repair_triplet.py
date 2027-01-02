import unittest

import numpy as np
import rtm_repair_triplet_verify as audit


class TrainingAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = audit.io.load(audit.data.DEST, audit.PINS[6170])

    def test_rewire(self):
        ids, target = audit.rewire.counterexamples(self.a)
        a, b = ids.T
        x = audit.score.canonical(self.a, "two")
        np.testing.assert_array_equal(x[a][:, [3, 1, 2, 0, 4, 5]], x[b])
        np.testing.assert_array_equal(x[a].sum(1), x[b].sum(1))
        np.testing.assert_array_equal(target[:, 0], ~target[:, 1])
        for key in ("two_pair", "two_raw"):
            np.testing.assert_array_equal(self.a[key][a], self.a[key][b])

    def test_address_invariance_and_input_boundary(self):
        a = dict(self.a)
        inputs = audit.policy.encode(a, "two")
        a["two_order"] = a["two_order"][:, ::-1]
        a["train_target"] = -a["train_target"]
        for k in ("source", "context", "query"):
            a["two_" + k] = 123456 - a["two_" + k]
        for x, y in zip(inputs, audit.policy.encode(a, "two"), strict=True):
            np.testing.assert_array_equal(x, y)
        for prefix in ("two", "three"):
            self.assertNotIn(prefix + "_target", a)
            self.assertFalse(
                np.intersect1d(a["train_source"], a[prefix + "_source"]).size
            )

    def test_reference_coverage(self):
        for paths, prefix in enumerate(("two", "three"), 2):
            w = audit.score.weights(self.a, prefix, paths)
            self.assertAlmostEqual(float(w.sum()), 3)
            self.assertAlmostEqual(float(w[:, :, 1].sum()), 0.3)

    def test_one_seed_failure(self):
        avg = np.zeros((2, 2, 2, 9, 5))
        avg[:, :, :, 0, 0] = 0.75
        avg[:, :, :, 0, -1] = 0.10
        avg[:, :, :, 6:, -1] = 0.11
        mass = np.ones((2, 2, 2, 3))
        mass[1, 0, 1, 0] = 0.749
        paired = np.ones((2, 2, 9))
        ok = np.ones((2, 2, 4), bool)
        z = audit.detail.gates(avg, mass, paired, np.array([0.085, 0.085]), ok)
        np.testing.assert_array_equal(z["success"], [[True, False], [True, True]])
        np.testing.assert_array_equal(z["success"], z["distinct"])
