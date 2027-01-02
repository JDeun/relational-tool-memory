"""Independent explicit-copy reference for the fixed second-probe budget."""

import unittest

import numpy as np
from rtm_repair_memodaycost_score import evaluate


def _sample():
    n = 12
    rng = np.random.default_rng(212)
    # Deliberately frequent score ties and unequal gains by reader.
    policy = {
        "fork": (np.arange(n)[None, :] + np.arange(4)[:, None]) % 4,
        "value": rng.integers(4, size=(2, n, 4, 4)) / 4,
        "uncertainty": rng.integers(4, size=(2, n, 4, 4)) / 4,
    }
    score = {
        "receipt": rng.integers(4, size=(n, 4, 2)),
        "byGroup": rng.integers(5, size=(2, 3, n, 4, 10)) / 4,
    }
    return policy, score


class DayCostScore(unittest.TestCase):
    def test_explicit_bootstrap_copies(self):
        policy, score = _sample()
        z = evaluate(policy, score)
        n = len(score["receipt"])
        draws = np.random.default_rng(838904).integers(n, size=(4096, n))
        copies = np.vstack((np.arange(n), np.sort(draws, axis=1)))
        for model in range(2):
            panels = np.zeros((4, 4097, 7))
            for panel, fork in enumerate(policy["fork"]):
                for method, arm in enumerate((0, 0, 0, 0, 1, 2, 9)):
                    predictor = max(method - 3, 0)
                    metric = "uncertainty" if method == 1 else "value"
                    receipt = score["receipt"][np.arange(n), fork, 0]
                    priority = policy[metric][model, np.arange(n), receipt, predictor]
                    after = score["byGroup"][model, 0, np.arange(n), fork, arm]
                    before = score["byGroup"][model, 1, np.arange(n), fork, arm]
                    if method == 3:
                        selected = np.full(copies.shape, 0.25)
                    else:
                        key = priority if method == 2 else -priority
                        ranks = np.argsort(key[copies], axis=1, kind="stable")
                        selected = np.zeros(copies.shape)
                        np.put_along_axis(selected, ranks[:, : n // 4], 1, axis=1)
                    np.testing.assert_array_equal(
                        z["assignment"][model, panel, :, method], selected[0]
                    )
                    observed = after[copies] * selected + before[copies] * (
                        1 - selected
                    )
                    np.testing.assert_array_equal(
                        z["success"][model, panel, :, method], observed[0]
                    )
                    panels[panel, :, method] = observed.mean(axis=1)
            np.testing.assert_allclose(z["byPanel"][model], panels[:, 0])
            means = panels.mean(axis=0)
            controls = np.column_stack((means[:, 1:4], means[:, 4:].max(axis=1)))
            delta = means[:, :1] - controls
            np.testing.assert_allclose(z["accuracy"][model], means[0])
            np.testing.assert_allclose(z["delta"][model], delta[0], atol=1e-12)
            np.testing.assert_allclose(
                z["interval"][model],
                np.percentile(delta[1:], (2.5, 97.5), axis=0).T,
                atol=1e-12,
            )

    def test_assignment_cannot_use_second_receipt_or_score(self):
        policy, score = _sample()
        initial = evaluate(policy, score)["assignment"]
        score["receipt"][..., 1] ^= 3
        score["byGroup"] = 1 - score["byGroup"]
        np.testing.assert_array_equal(evaluate(policy, score)["assignment"], initial)
        np.testing.assert_array_equal(initial.sum(axis=2), 3)

    def test_all_ties_and_uniform_expectation(self):
        policy, score = _sample()
        policy["value"].fill(0)
        policy["uncertainty"].fill(0)
        score["byGroup"][:, 0] = 1
        score["byGroup"][:, 1] = 0
        z = evaluate(policy, score)
        ranked = np.delete(z["assignment"], 3, axis=-1)
        np.testing.assert_array_equal(ranked[:, :, :3], 1)
        np.testing.assert_array_equal(ranked[:, :, 3:], 0)
        np.testing.assert_array_equal(z["assignment"][..., 3], 0.25)
        np.testing.assert_array_equal(z["accuracy"], 0.25)
        np.testing.assert_array_equal(z["interval"], 0)
        self.assertFalse(z["improved"].any())

    def test_reject_duplicated_futures(self):
        policy, score = _sample()
        policy["fork"][0] = policy["fork"][1]
        with self.assertRaises(ValueError):
            evaluate(policy, score)
