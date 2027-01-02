import unittest

import numpy as np
import rtm_repair_memobind_verify as verify


def capture(reverse=False):
    name = np.zeros((32, 2, 2, 2, 2), dtype=np.float32)
    name[..., 0, 0] = [1, -1]
    function = -name if reverse else name.copy()
    role = np.zeros((32, 2, 2, 2, 2, 2, 2), dtype=np.float32)
    # First header order is correct, reversed order has a larger wrong gap.
    role[..., 0, 0, 0] = 2 * np.eye(2) - 1
    role[..., 1, 0, 0] = -2 * role[..., 0, 0, 0]
    logits = np.zeros((10, 2, 1024, 2), dtype=np.float32)
    x = logits.reshape(10, 2, 32, 2, 2, 2, 2, 2, 2)
    # Off copies the slip. Joint reports the world, old inverts it, distance
    # ties, and external gives the answer opposite the printed slip.
    x[0, ..., 0] = np.array([1, -1])[:, None] * [1, -1]
    x[2, ..., 0] = np.array([1, -1]).reshape(2, 1, 1, 1, 1, 1, 1) * [1, -1]
    x[1] = -x[2]
    x[3] = -x[0]
    return {"name": name, "function": function, "role": role, "logits": logits}


class MemoBindVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = {"runs": np.tile(["(2, 8)", "2", "8"], (32, 3, 1))}
        cls.z = verify.decisions(cls.d, [capture(), capture(True)])
        cls.y = verify.rebuild(cls.z)

    def test_matching_and_inverted_role_readers(self):
        self.assertEqual(self.z["gates"].shape, (2, 32, 2, 2, 2, 5))
        expected = np.array([[1, 1, 0, 1, 1], [0, 1, 0, 1, 1]])
        np.testing.assert_array_equal(self.y["both"], expected)
        for m, lang in np.ndindex(2, 2):
            np.testing.assert_array_equal(self.y["byLanguage"][:, m, lang], expected)

    def test_source_votes_keep_literal_and_world_separate(self):
        v = self.z["votes"]
        self.assertEqual(v.shape, (2, 32, 2, 2, 2, 2, 2, 7))
        # A request for name zero switches from function to slip with the header.
        np.testing.assert_array_equal(
            v[0, 0, 0, 0, 0, 0],
            [[1, 1, 1, -1, 1, 0, -1], [-1, 1, -1, 1, -1, 0, -1]],
        )
        np.testing.assert_array_equal(
            v[0, 0, 0, 1, 0, 0],
            [[1, 1, 1, 1, 1, 1, 1], [1, 1, -1, 1, 1, 1, 1]],
        )
        np.testing.assert_array_equal(
            self.y["accuracy"],
            [
                [1, 0.75, 0.75, 0.5, 1, 0.75, 0.75],
                [0.5, 0.75, 0.75, 0.5, 0.5, 0.5, 0.25],
            ],
        )
        adjusted = np.where(
            self.y["accuracy"][:, :1] == self.y["accuracy"][:, 1:], 1, 24 / 2**16
        )
        np.testing.assert_array_equal(self.y["adjusted"], adjusted)

    def test_different_tie_rules_for_names_roles_and_predictions(self):
        r = {k: v.astype(float) for k, v in capture().items()}
        r["name"][0, 0, 0] = [[0, 0], [1e-12, 0]]
        r["function"][0, 0, 0] = 0
        r["role"][0, 0, 0, 0] = [[[0, 0], [0, 1e-12]]] * 2
        np.testing.assert_array_equal(verify._gates(r)[0, 0, 0, 0], [1, 0, 1, 1, 1])
        r["name"][0, 0, 0, 1, 0] = 1.01e-12
        np.testing.assert_array_equal(verify._gates(r)[0, 0, 0, 0], [0, 0, 1, 0, 1])
        np.testing.assert_array_equal(
            verify._vote(np.array([1.1e-12, 1e-12, -1e-12, -1.1e-12])), [1, 0, 0, -1]
        )

    def test_joint_success_requires_same_item_across_mappings(self):
        g = self.z["gates"].copy()
        g[0, :8, 1, 0, :, 0] ^= True
        g[0, 8:16, 1, 1, :, 0] ^= True
        y = verify.rebuild({**self.z, "gates": g})
        np.testing.assert_array_equal(y["byLanguage"][0, :, :, 0], [[1, 0.75]] * 2)
        self.assertEqual(y["both"][0, 0], 0.75)

    def test_grouped_two_sided_holm(self):
        d = np.zeros((2, 32, 6), dtype=np.int64)
        n = np.arange(4, 16).reshape(2, 6)
        for m, c in np.ndindex(n.shape):
            d[m, : n[m, c], c] = 64 if m == 0 else -64
        # Exactly two extremal sign choices on the nonzero styles.
        np.testing.assert_array_equal(verify._adjusted(d), 2 * (n - 3) / 2.0**n)
        d[:, 16:] = -d[:, :16]
        np.testing.assert_array_equal(verify._adjusted(d), 1)

    def test_invalid_capture(self):
        r = capture()
        r["role"][0, 1, 1, 0, 1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            verify._gates(r)
        with self.assertRaises(ValueError):
            verify.decisions(self.d, [capture()])
        with self.assertRaises(ValueError):
            verify.rebuild({**self.z, "votes": self.z["votes"][..., :6]})
