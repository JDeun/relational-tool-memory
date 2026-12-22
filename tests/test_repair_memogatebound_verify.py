"""Independent tests of gate ceilings with observable and hidden collisions."""

import unittest

import numpy as np
import rtm_repair_memogatebound_verify as bound


class Bounds(unittest.TestCase):
    def setUp(self):
        # Only the first tool input reveals a version. Reversing temporal
        # order moves the evidence, while the uninformative value remains 7.
        runs = np.tile([["A", "2", "3"], ["B", "7", "7"], ["C", "1", "9"]], (64, 1, 1))
        h, r = np.indices((2, 2))
        bucket = np.tile(np.stack((2 * h, r)), (64, 1, 1, 1))
        i, j = np.indices((13, 13)).reshape(2, -1)
        votes = np.zeros((2, 3, 64, 2, 2, 2, 17), np.int8)
        for idx in (14, 11):
            votes[..., idx] = 1 - 2 * np.stack((h, r))
            votes[..., idx + 1] = -votes[..., idx]
        self.d = {"runs": runs}
        self.x = {
            "vote": votes,
            "actions": np.ones((3, 169, 64, 2, 2, 2, 3), np.int8),
            "rates": np.array(bound._RATES) / 20,
            "profile": np.where(abs(i - j) < 2, 1, 2 * (i < j)),
        }
        self.a = {"bucket": bucket}
        prior = np.full((2, 2, 19), 0.5)
        prior[:, 0, [0, 13]] = 0.79
        self.b = {"summary": prior}

    def test_only_one_informative(self):
        # Since all error probabilities are below 1/2, the best observable
        # policy follows the single informative value irrespective of the audit.
        expected = np.array([0.5, 0.79, 0.79, 1.0, 0.79, 0.395, 0.105, 1.0])
        y = {
            "table": np.tile(expected, (3, 16, 1)),
            "summary": np.tile(expected, (3, 1)),
            "possible": np.tile([True, False], (2, 1)),
        }
        bound.verify(self.d, self.x, self.b, self.a, y)
        y["table"][0, 0, 2] = 1
        with self.assertRaises(AssertionError):
            bound.verify(self.d, self.x, self.b, self.a, y)

    def test_direct_threshold(self):
        # Set ridge to a tie so the limiting control is the external reader.
        self.x["vote"][..., 11:13] = 0
        fixed = self.b["summary"]
        fixed[:, 0, 13] = 0.5
        fixed[:, 0, 7] = [0.77 + 5e-13, 0.77 + 2e-12]
        table = bound._table(self.d, self.x, self.a)
        y = {
            "table": table,
            "summary": table.mean(1),
            "possible": np.array([[True, True], [True, False]]),
        }
        bound.verify(self.d, self.x, self.b, self.a, y)

    def test_uninformative(self):
        self.d["runs"][:, 0, 2] = "2"
        self.a["bucket"].fill(0)
        for i in (14, 11):
            self.x["vote"][..., i] = 1
            self.x["vote"][..., i + 1] = -1
        table = bound._table(self.d, self.x, self.a)
        np.testing.assert_allclose(
            table,
            np.tile([0.5, 0.5, 0.5, 1.0, 0.5, 0.25, 0.25, 1.0], (3, 16, 1)),
            atol=1e-12,
            rtol=0,
        )

    def test_rate_and_observation_dependence(self):
        prob = bound._counts()

        # Later audits with many errors predict a higher rate of recent
        # errors. Marginalizing rates before multiplying would lose this.
        def error(index):
            values = prob[:, :, index]
            return (values[:, 1, 0].sum() + values[:, 0, 1].sum()) / values.sum()

        self.assertLess(error(0), error(12))

    def test_hidden_version_not_available(self):
        self.a["bucket"][0, 0, 0, 1] = 1
        with self.assertRaises(ValueError):
            bound._table(self.d, self.x, self.a)
        self.a["bucket"][0, 0, 0, 1] = 0
        self.x["actions"][0, 0, 0, 0, 0, 1, 0] = 2
        with self.assertRaises(AssertionError):
            bound._table(self.d, self.x, self.a)
