import unittest

import numpy as np
import rtm_repair_memotwoend_data as data
import rtm_repair_memotwoend_policy as policy
import rtm_repair_memotwoquote_policy as old


class PunctuationTest(unittest.TestCase):
    def test_transform(self):
        self.assertEqual(data.transform("Read “A?” now.", 1), "Read “A.” now.")
        self.assertEqual(data.transform("Do “A.” now?", 0), "Do “A” now?")
        self.assertEqual(data.transform("A", 1), "A.")
        self.assertRaises(ValueError, data.transform, "Do “A", 0)

    def inputs(self):
        x = np.random.default_rng(32).normal(size=(60, 7))
        k = x @ x.T
        p = {
            "index": np.arange(15 * 4).reshape(-1, 4),
            "quoted": np.arange(15) % 2 == 0,
            "trainKind": np.array([0, 1, 5, 6]),
        }
        return p, k

    def test_original_uses_prior_equations(self):
        p, k = self.inputs()
        pick = np.r_[0:4, 12:15]
        old_score = old.readout(
            k, p["index"][pick, :3], p["quoted"][pick], p["trainKind"]
        )
        s = policy.readers(p, k, k, k)
        np.testing.assert_allclose(s[:, 1], old_score[:, 0])
        np.testing.assert_allclose(s[:, 1], s[:, 5])
        np.testing.assert_allclose(s[:, 0], s[:, 3])
        np.testing.assert_allclose(s[:, :2], policy.readers(p, k))

    def test_duplicate_weight_no_twin(self):
        p, k = self.inputs()
        p["index"][4:8] = p["index"][8:12] = p["index"][:4]
        s = policy.readers(p, k, k, k)
        np.testing.assert_allclose(s[:, 0], s[:, 1])
        p["index"] = p["index"][:13]
        p["quoted"] = p["quoted"][:13]
        np.testing.assert_allclose(s[:1], policy.readers(p, k, k, k), atol=1e-12)

    def test_distinct_training_endings_primal(self):
        p, k = self.inputs()
        x = np.random.default_rng(32).normal(size=(60, 7))

        # Primal solution using explicitly listed views and target order.
        def project(refs, labels, col, ridge):
            examples = x[p["index"][refs, col]]
            query = x[p["index"][12:, col]]
            return query @ np.linalg.solve(
                examples.T @ examples + ridge * np.eye(7), examples.T @ np.array(labels)
            )

        wrapper = project([0, 1], [1, -1], 1, 0.1)
        wrapper[~p["quoted"][12:]] = 1
        both = project([6, 7, 10, 11], [1, -1, 1, -1], 2, 0.2)
        full = project([4, 5, 6, 7, 8, 9, 10, 11], [1, -1, 1, -1] * 2, 0, 0.2)
        scores = policy.readers(p, k, k, k)
        np.testing.assert_allclose(scores[:, 0], np.minimum(wrapper, both), atol=1e-12)
        np.testing.assert_allclose(scores[:, 4], full, atol=1e-12)
