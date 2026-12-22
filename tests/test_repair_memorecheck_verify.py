import unittest

import numpy as np
import rtm_repair_memorecheck_policy as policy
import rtm_repair_memorecheck_score as score
import rtm_repair_memorecheck_verify as verify


def synthetic():
    """The old and probe inputs are identical. The request must never be parsed."""
    runs = np.array([[["(1, 5)", "1", "5"], ["(1, 5)", "1", "5"], ["unused"] * 3]] * 32)
    rng = np.random.default_rng(7443)
    votes = rng.integers(-1, 2, (2, 32, 2, 2, 17), dtype=np.int8)
    return {"runs": runs}, {"votes": votes, "passed": np.array([True, False])}


class MemoRecheckVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.f = synthetic()
        cls.z = verify.decisions(cls.d, cls.f)

    def test_all_conflict_routes_and_scores(self):
        verify._check(policy.freeze(self.d, self.f), self.z)
        np.testing.assert_array_equal(self.z["sim"][:, (0, 1), (0, 1)], 1)
        self.assertTrue((self.z["sim"][:, 0, 1] < 1).all())
        # Each group contains asymmetric scores, partial ties and both vote signs.
        rng = np.random.default_rng(7441)
        z = {**self.z, "sim": rng.integers(0, 4, (32, 2, 2)) / 4}
        verify._check(score.evaluate(z), verify.rebuild(z))

    def test_conditional_error_discovery(self):
        # Internal prediction copies the old key. Text copies the probe, direct ties.
        read = np.zeros_like(self.z["read"])
        read[..., 0] = [[1, 1], [-1, -1]]
        read[..., 1] = [[1, -1], [1, -1]]
        ignore = np.zeros_like(self.z["ignore"])
        ignore[..., 0] = [1, -1]
        y = verify.rebuild({**self.z, "read": read, "ignore": ignore})
        for i, (old, probe) in enumerate(self.z["env"]):
            split = old * (1 - probe) + probe * (1 - old)
            error_split = old * (1 - probe) / split
            error_agree = old * probe / (1 - split)
            # A split wins low if any item splits, high only if all four split.
            chosen_split = np.array([1 - (1 - split) ** 4, split, split**4])
            hit = chosen_split * error_split + (1 - chosen_split) * error_agree
            np.testing.assert_allclose(
                y["hit"][i], np.tile(hit, (8, 1)), atol=1e-12, rtol=0
            )
            expected = np.r_[1 - old + hit / 4, 1 - old, 1 - probe]
            np.testing.assert_allclose(
                y["rate"][i, :, :, 0], np.tile(expected, (8, 2, 1)), atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                y["half"][i, :, :, 0],
                np.tile(1 - old + hit / 8, (8, 2, 1)),
                atol=1e-12,
                rtol=0,
            )
            np.testing.assert_allclose(y["rate"][i, :, :, 1, :4], 1 - probe)
            np.testing.assert_array_equal(y["rate"][i, :, :, 2], 0.5)
        np.testing.assert_array_equal(y["valid"], [True, False])

    def test_uniform_ties_and_two_way_ties(self):
        sim = np.ones((32, 2, 2))
        sim[8:16] = 0.2
        sim[16:24] = 0.2
        sim[24:32] = 0.6
        prob = verify._ranks(sim) / verify._RANK
        np.testing.assert_array_equal(prob[:, 8:24, ..., 0], 0.5)
        np.testing.assert_array_equal(prob[:, :8, ..., 2], 1)
        np.testing.assert_array_equal(prob[..., 1], 0.25)
        all_tied = verify.rebuild({**self.z, "sim": np.ones_like(sim)})
        np.testing.assert_allclose(
            all_tied["hit"], np.tile(self.z["env"][:, 0, None, None], (1, 8, 3))
        )
        self.assertFalse(all_tied["valid"].any())

    def test_reject_bad_inputs_and_saved_fields(self):
        bad = self.f["votes"].copy()
        bad[0, 0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            verify.decisions(self.d, {**self.f, "votes": bad})
        for key, replacement in (
            ("sim", np.full_like(self.z["sim"], np.nan)),
            ("groups", self.z["groups"].T),
            ("read", self.z["read"].astype(float)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify._check({**self.z, key: replacement}, self.z)
        with self.assertRaises(AssertionError):
            verify._check({**self.z, "bars": self.z["bars"] + 2e-12}, self.z)
