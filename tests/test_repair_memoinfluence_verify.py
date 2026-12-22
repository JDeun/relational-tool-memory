import unittest

import numpy as np
import rtm_repair_memoinfluence_policy as policy
import rtm_repair_memoinfluence_score as score
import rtm_repair_memoinfluence_verify as verify


def synthetic():
    rng = np.random.default_rng(7455)
    votes = rng.integers(-1, 2, (2, 32, 2, 2, 13), dtype=np.int8)
    votes[..., 2] = [1, -1]
    # Orthogonal toy features. The similarity reader must never parse the query.
    phi = np.tile(np.eye(2), (32, 3, 1, 1))
    runs = np.array([[["(2, 4)", "2", "4"], ["(3, 1)", "3", "1"], ["unused"] * 3]] * 32)
    return (
        {"runs": runs, "testPhi": phi},
        {"votes": votes, "passed": np.array([True, False])},
    )


class MemoInfluenceVerify(unittest.TestCase):
    def test_two_observed_keys_and_fixed_cosine(self):
        d, f = synthetic()
        z = verify.decisions(d, f)
        verify.ranks._check(policy.freeze(d, f), z)
        for probe in (0, 1):
            np.testing.assert_array_equal(
                z["read"][..., 1 - probe, probe, 0], f["votes"][..., probe, 9]
            )
            np.testing.assert_array_equal(z["read"][..., 1 - probe, probe, 1], 0)
            np.testing.assert_array_equal(z["ignore"][..., probe, 1], 1 - 2 * probe)
        np.testing.assert_array_equal(z["ignore"][..., 0], f["votes"][..., 10])

    def test_two_display_tie_boundary(self):
        d, f = synthetic()
        d["testPhi"][0, :2, 0] = [0.5e-12, 0.0]
        d["testPhi"][1, :2, 0] = [0.51e-12, 0.0]
        f["votes"][:, 0, :, 0, 2] = 0
        z = verify.decisions(d, f)
        for item, expected in enumerate((0, 1)):
            np.testing.assert_array_equal(z["read"][:, item, :, 0, 0, 1], expected)
            np.testing.assert_array_equal(z["ignore"][:, item, :, 0, 1], expected)

    def test_random_votes_and_partial_similarity_ties(self):
        z = verify.decisions(*synthetic())
        rng = np.random.default_rng(7453)
        z["sim"] = rng.integers(0, 4, (32, 2, 2)) / 4
        y = verify.rebuild(z)
        self.assertEqual(y["rate"].shape, (9, 8, 2, 2, 6))
        self.assertEqual(y["hit"].shape, (9, 8, 2, 2, 4))
        verify.ranks._check(score.evaluate(z), y)

    def test_language_specific_allocations(self):
        z = verify.decisions(*synthetic())
        z["sim"][:] = 1
        # One language copies the past key, so change detects a split. The
        # other always follows the probe, giving a four-way tie on every item.
        z["read"][:, :, 0, :, :, 0] = [[1, 1], [-1, -1]]
        z["read"][:, :, 1, :, :, 0] = [[1, -1], [1, -1]]
        z["ignore"][..., 0] = [1, -1]
        y = verify.rebuild(z)
        for i, (old, probe) in enumerate(z["env"]):
            split = old * (1 - probe) + probe * (1 - old)
            error_given_split = old * (1 - probe) / split
            error_given_agreement = old * probe / (1 - split)
            # Most change wins a split unless all four agree. Least change
            # wins a split only if all four split. Uniform and low sim tie.
            chance = np.array([1 - (1 - split) ** 4, split, split, split**4])
            found = chance * error_given_split + (1 - chance) * error_given_agreement
            hit = (found + old) / 2
            keep = 1 - (old + probe) / 2
            rate = np.r_[keep + found / 8, keep, 1 - probe]
            np.testing.assert_allclose(
                y["hit"][i, :, :, 0], np.tile(hit, (8, 2, 1)), atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                y["rate"][i, :, :, 0], np.tile(rate, (8, 2, 1)), atol=1e-12, rtol=0
            )
        np.testing.assert_array_equal(y["valid"], [[True, True], [False, False]])

    def test_mean_worst_and_omitted_group_gates(self):
        passed = np.ones(2, dtype=bool)
        rate = np.full((9, 8, 2, 2, 6), 0.5)
        rate[..., 0, 0] = 0.52
        # Model zero gains only on one group against random, and loses too
        # much in a single environment against low similarity.
        rate[:, 1:, 0, 0, 1] = 0.52
        rate[:, 0, 0, 0, 1] = 0.40
        rate[2, :, 0, 0, 2] = 0.54
        rate[:, :, 1, 0, 1] = 0.511
        np.testing.assert_array_equal(
            verify._valid(rate, passed), [[False, False], [False, True]]
        )

    def test_invalid_inputs(self):
        d, f = synthetic()
        bad = d["testPhi"].copy()
        bad[0, 0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            verify.decisions({**d, "testPhi": bad}, f)
        f["votes"][0, 0, 0, 0, 2] = -1
        with self.assertRaises(AssertionError):
            verify.decisions(d, f)
