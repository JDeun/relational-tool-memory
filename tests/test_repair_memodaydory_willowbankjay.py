import unittest

import numpy as np
import rtm_repair_memodaydory_willowbankjay as b


class Design(unittest.TestCase):
    def test_linear_counterexample(self):
        self.assertEqual(b.proof()[-1], ["1/2", "27/56"])

    def test_linear_covariance(self):
        H = np.array([[1.0, 2.0], [2.0, 1.0]])
        P = np.array([[0.8, 0.05], [0.05, 0.6]])
        R = [0.3, 0.6]
        exact = np.linalg.inv(np.linalg.inv(P) + H.T @ np.diag(np.reciprocal(R)) @ H)
        b.close(b.direct_cov(P, list(H), R), exact)

    def test_public(self):
        seed = 246366001
        trained = b.m.d.fit_shared(seed)
        k = 3
        model = (trained, b.m.d.fit_one(seed + 100 * k, k, trained)[1])
        for off in (90, 95):
            result = b.validation(seed + off + 100 * k, k, model, off == 95)
            self.assertTrue(result["edited"])
            self.assertEqual(
                result["scores"]["active"][1:], result["scores"]["direct"][1:]
            )
