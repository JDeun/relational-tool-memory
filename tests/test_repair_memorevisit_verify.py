"""Synthetic record repairs and independent half-point identities for R7607."""

import unittest

import numpy as np
import rtm_repair_memorevisit_verify as audit


def _fixture():
    actions = np.zeros((2, 32, 8, 2, 2, 5, 6), np.int8)
    for a, b in np.ndindex(2, 2):
        first, last = 1 - 2 * a, 1 - 2 * b
        selected = np.array([(first + last) // 2, first, last, first, last])
        row = actions[:, :, :, a, b]
        row[..., 0] = row[..., 4] = selected
        row[..., 1] = -selected
        row[..., 3] = first
        row[..., 5] = last
    return {
        "actions": actions,
        "gate": np.zeros((81, 32, 2, 2, 3), np.int8),
        "values": np.tile([1.0, -1.0], (32, 2, 1)),
    }


class MemoRevisitVerify(unittest.TestCase):
    def test_precheck_selection_and_ties(self):
        risk = np.tile([0.25, 0.125], (81, 1))
        values = np.tile([0.125, -0.25], (32, 2, 1))
        pick = audit._pick(values, risk)
        np.testing.assert_array_equal(pick[0, 0, 0, 1], [1, 2, 0, 1, 2, 0])
        np.testing.assert_array_equal(pick[0, 0, 1, 0], [2, 2, 2, 1, 2, 0])
        values[0, 0, 0] = 0
        values[0, 1, 0] = 1e-12
        near = audit._pick(values, risk)
        np.testing.assert_array_equal(near[0, 0, 0, 0], [1, 2, 1, 1, 2, 0])
        values[0, 1, 0] = 9e-12
        far = audit._pick(values, risk)
        np.testing.assert_array_equal(far[0, 0, 0, 0], [0, 2, 0, 1, 2, 0])
        np.testing.assert_array_equal(near[:, :, 1], far[:, :, 1])

    def test_verified_reliability_and_strict_ratio(self):
        risk = np.tile([0.25, 0.125], (81, 1))
        values = _fixture()["values"]
        first, vote = audit._revised(values, risk, 0, 1, 0)
        np.testing.assert_array_equal(first, 1)
        np.testing.assert_array_equal(vote, 1)
        second, vote = audit._revised(values, risk, 0, 1, 1)
        # 1 versus 0.5 exactly. The second is favored but not selected alone.
        np.testing.assert_array_equal(second, 2)
        np.testing.assert_array_equal(vote, -1)
        values[:, 0, 0] = 0.99
        np.testing.assert_array_equal(audit._revised(values, risk, 0, 1, 1)[0], 4)
        values[:, 0, 0] = 0.25
        np.testing.assert_array_equal(audit._revised(values, risk, 0, 1, 0)[0], 4)
        np.testing.assert_array_equal(risk[0], [0.25, 0.125])

    def test_find_error_versus_recover_answer(self):
        x = _fixture()
        pick, y = audit.rebuild(x)
        acc, conf, found = y["expected"], y["conflict"], y["found"]
        np.testing.assert_array_equal(found[:, 0], found[:, 1])
        np.testing.assert_allclose(found[:, 2:], 0.5)
        np.testing.assert_allclose(acc[..., :7], 1)
        np.testing.assert_allclose(acc[..., 8], 0)
        np.testing.assert_allclose(acc[..., 9], 0.5)
        np.testing.assert_allclose(acc[..., 11:13], 1)
        np.testing.assert_allclose(acc[..., 13], 0.81)
        np.testing.assert_allclose(acc[..., 15], 0.81)
        # With a tied hidden prediction, a single error gives full credit
        # after a successful repair and half when checking the other input.
        for m in (0, 1):
            np.testing.assert_allclose(conf[m, :, 7], 0.5 + 0.5 * found[:, 0])
            np.testing.assert_allclose(
                acc[m, :, 7], 0.81 + 0.5 * (0.025 + 0.33 * found[:, 0])
            )
            np.testing.assert_allclose(conf[m, :, 10] + conf[m, :, 14], 1 + found[:, 0])
        z = {"pick": pick}
        audit.verify(x, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(x, z, dict(y, found=np.zeros_like(found)))
        pick[0, 0, 0, 0, 0] = 2
        with self.assertRaises(AssertionError):
            audit.verify(x, z, y)

    def test_matching_record_still_gets_priority(self):
        x = _fixture()
        # Only a favored or single-source action can yield a non-tie.
        x["actions"][..., 0, :] = 0
        _, y = audit.rebuild(x)
        np.testing.assert_allclose(y["expected"][..., 0], 1)
        np.testing.assert_allclose(y["expected"][..., 7], 0.5)
        np.testing.assert_allclose(y["expected"][..., 13], 0.5)
        x["actions"][1, 11, 2, ..., 0] = 0
        _, y = audit.rebuild(x)
        np.testing.assert_allclose(y["expected"][1, :, 0], 1 - 0.5 / 256)

    def test_bad_input_and_fixed_choices(self):
        x = _fixture()
        x["values"][:, 1] = 0
        pick, y = audit.rebuild(x)
        np.testing.assert_array_equal(pick[..., 0], 2)
        np.testing.assert_allclose(y["found"][:, 0], 0.5)
        np.testing.assert_allclose(y["expected"][..., 0], y["expected"][..., 4])
        x["values"][0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.rebuild(x)


if __name__ == "__main__":
    unittest.main()
