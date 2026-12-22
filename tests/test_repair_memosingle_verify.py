"""Synthetic cases for R7622 with no experiment file reads."""

import unittest

import numpy as np
import rtm_repair_memosingle_verify as audit


def _fixture():
    runs = np.array(
        [
            [[str((i // 4, j)), str((i, j, 0)), str((i, j, 1))] for j in range(3)]
            for i in range(32)
        ]
    )
    d = {"runs": runs, "testPhi": np.tile(np.eye(2), (32, 3, 1, 1))}
    actions = np.zeros((2, 32, 8, 8, 8, 5, 5), np.int8)
    for a, b in np.ndindex(8, 8):
        # Every single record identifies the parity of its own slot.
        # The angle mixture abstains. Distinct controls expose index swaps.
        actions[:, :, :, a, b, 0, 3:] = (1 - 2 * (a % 2), 1 - 2 * (b % 2))
    actions[..., 2, :] = -actions[..., 0, :]
    actions[..., 4, :] = actions[..., 0, :]
    return d, {"actions": actions, "full": actions[..., 0, :].copy()}


class MemoSingleVerify(unittest.TestCase):
    def test_all_controls_and_equal_cause_weights(self):
        d, x = _fixture()
        useful, y = audit.rebuild(d, x)
        np.testing.assert_array_equal(useful, 1)
        np.testing.assert_array_equal(y["byCause"][0, :, 1], [0.5, 0.75, 1])
        np.testing.assert_array_equal(y["byCause"][1, :, 4], [0.5, 0.75, 1])
        np.testing.assert_array_equal(
            y["expected"], [[1, 0.75, 1, 1, 0.75, 0, 0.5, 1, 1, 1, 1, 1, 0.75]] * 2
        )
        z = {"useful": useful}
        audit.verify(d, x, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, x, z, dict(y, byCause=y["byCause"] + 0.001))
        z["useful"][0, 1, 2] = 0
        with self.assertRaises(AssertionError):
            audit.verify(d, x, z, y)

    def test_distinguish_usefulness_from_low_similarity(self):
        d, x = _fixture()
        # First record is the most discriminative. The older rule verifies
        # the less similar second record. Alter only the single-record path.
        d["testPhi"][:, 1] = np.sqrt(0.5)
        x["actions"][..., 0, 4] *= -1
        useful, y = audit.rebuild(d, x)
        np.testing.assert_array_equal(useful, 2)
        np.testing.assert_array_equal(y["expected"][0, [0, 2, 3]], [1, 0.5, 0])
        np.testing.assert_array_equal(y["expected"][0, [8, 11]], [1, 1])

    def test_identical_value_is_not_a_changed_record(self):
        d, x = _fixture()
        d["runs"][:, 0, 1:] = ["x", "y"]
        _, y = audit.rebuild(d, x)
        # A quarter of all foreign checks collide with the original slot.
        np.testing.assert_array_equal(
            y["byCause"][0, 2, [0, 1, 4, 11, 12]], [1, 0.875, 0.875, 1, 0.875]
        )

    def test_absolute_contrast_and_cosine_normalization(self):
        margin = np.zeros((32, 2, 8))
        margin[0, 0, :3] = [-1e-12, -1.01e-12, -1]
        margin[0, 1, 1] = 0.5
        useful = audit._select(margin)
        np.testing.assert_array_equal(useful[0, :3, 0], [1, 2, 2])
        np.testing.assert_array_equal(useful[0, :3, 1], [0, 0, 2])
        np.testing.assert_array_equal(audit._cosine(0.25, -1, False), [1, -1, -1])
        np.testing.assert_array_equal(audit._cosine(0.25, -1, True), [1, -1, 1])
        np.testing.assert_array_equal(audit._cosine(1.4e-12, 0, False), [1, 0, 0])

    def test_single_condition_and_invalid_input(self):
        d, x = _fixture()
        x["actions"][1, 9, 5, ..., 0, :] = 0
        _, y = audit.rebuild(d, x)
        np.testing.assert_array_equal(y["expected"][:, 0], [1, 1 - 0.5 / 256])
        x["full"][0, 0, 0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            audit.rebuild(d, x)


if __name__ == "__main__":
    unittest.main()
