import unittest

import numpy as np
import rtm_identifier_once as direct
import rtm_identifier_once_score as score


class TestOnce(unittest.TestCase):
    def test_invisible_answers_and_folds(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(224, 2))
        order = rng.permutation(224)
        choice = direct.draws()[0]
        lengths = np.full(len(x), 7)
        ref = direct.select(x, lengths, order, choice)
        x[np.setdiff1d(np.arange(224), ref["index"])] = np.nan
        sparse = direct.select(x, lengths, order, choice)
        for k in ref:
            np.testing.assert_array_equal(ref[k], sparse[k])
        x[ref["index"][64:]] += np.array([700, 0])
        altered = direct.select(x, lengths, order, choice)
        for k in ("cv", "scale", "bias"):
            np.testing.assert_array_equal(ref[k], altered[k])
        offset = direct.select(x + np.array([2.0, 0]), lengths, order, choice)
        np.testing.assert_allclose(
            offset["score"], altered["score"], rtol=0, atol=1e-10
        )

    def test_risk_before_averaging(self):
        prob = np.full((2, 2, 2, 2, 48), 0.5)
        prob[:, 0, 1] = 1
        prob[:, 1, 1] = 0
        mask = np.zeros((2, 2, 2, 2, 2, 48), bool)
        p = {
            "prob": prob,
            "mask": mask,
            "tokens": np.ones((2, 2, 112)),
            "internalTokens": np.array([111, 112]),
        }
        truth = np.arange(48) % 2
        events = {
            "truth": np.array([[truth, 1 - truth], [1 - truth, truth]]),
            "reply": np.full((16, 2, 2, 48), 2),
        }
        v = score.score(p, events)
        np.testing.assert_allclose(v["mean"][:, :, 1], 0.3125)
        np.testing.assert_allclose(v["mean"][:, :, 0], 0.25)
        np.testing.assert_array_equal(v["tokenOk"], [False, True])
