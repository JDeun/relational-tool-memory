"""Synthetic two-display interventions and style tests for R7487."""

import unittest

import numpy as np
import rtm_repair_memodelta_verify as audit


def _fixture():
    gates = np.ones((2, 32, 2, 2, 2, 5), dtype=bool)
    gates[0, ..., 0] = np.eye(2, dtype=bool)
    gates[1, ..., 0] = False
    old = {"gates": gates, "fixed": np.zeros((32, 2))}
    logits = np.zeros((10, 2, 1024, 2), dtype=np.float64)
    x = logits.reshape(10, 2, 32, 2, 2, 2, 2, 2, 2)
    # A large slip preference masks a real directional change from the write.
    signs = np.array([1, -1])
    x[0, ..., 0] = 3 * signs[:, None] * signs
    x[4, ..., 0] = signs.reshape(2, 1, 1, 1, 1, 1, 1) * signs
    x[2] = x[0] + x[4]
    x[3] = x[0] - x[4]
    x[7] = x[3]
    x[8] = x[0]
    x[9] = x[2]
    return old, [{"logits": logits}, {"logits": logits.copy()}]


class MemoDeltaVerify(unittest.TestCase):
    def test_conditional_and_unconditional_choices(self):
        z = audit.decisions(*_fixture())
        y = audit.rebuild(z)
        np.testing.assert_array_equal(
            z["paths"][0, 0, 0, 0, 0, 1, 0], [1, -1, 1, -1, 0, -1, 0, 1, -1]
        )
        np.testing.assert_array_equal(z["votes"][0, 0, 0, 0, 1, 1, 0], -1)
        np.testing.assert_array_equal(z["votes"][1, 0, 0, 0, 0, 1, 0], -1)
        np.testing.assert_array_equal(
            y["functionOnly"], [[1, 0.5, 1, 0, 0.5, 0, 0.5, 1, 0.5]] * 2
        )
        np.testing.assert_array_equal(
            y["accuracy"][0], [1, 0.75, 1, 0.5, 0.75, 0.5, 0.75, 1, 0.75]
        )
        np.testing.assert_array_equal(y["accuracy"][1], 0.75)
        np.testing.assert_array_equal(y["agreement"], 1)
        p = 16 / 65536
        np.testing.assert_array_equal(y["adjusted"][0], [p, 1, p, p])
        np.testing.assert_array_equal(y["adjusted"][1], 1)

    def test_restoration_and_tie_boundaries(self):
        old, raw = _fixture()
        old["fixed"][0] = [1e-12, -1.01e-12]
        x = raw[0]["logits"]
        x[:, :, :2] = 0
        x[2, 0, 1, 1] = 1e-12
        x[3, 1, 1, 0] = 1.01e-12
        x[9, 0, 1, 1] = 1.01e-12
        z = audit.decisions(old, raw)
        np.testing.assert_array_equal(
            z["paths"][0, 0, 0, 0, 0, 0],
            [
                [0, 0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, -1, -1, 0, 0, 0, -1],
            ],
        )

    def test_agreement_only_counts_function_requests(self):
        z = audit.decisions(*_fixture())
        z["paths"][1, :, :, 1, 0, ..., 2] = 0
        z["paths"][1, 0, 0, 1, 1, 0, 0, 2] = 0
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["agreement"], [1, 511 / 512])
        self.assertEqual(y["functionOnly"][1, 2], 1023 / 1024)
        self.assertEqual(y["accuracy"][1, 2], 0.75)

    def test_style_pairing_and_joint_holm(self):
        d = np.zeros((2, 32, 4), dtype=np.int64)
        n = np.arange(6, 14).reshape(2, 4)
        for model, j in np.ndindex(2, 4):
            d[model, : n[model, j], j] = (-1) ** model * 32
        # Each nonzero style must carry the same sign to reach either extreme.
        np.testing.assert_array_equal(audit._adjusted(d), 2 * (n - 5) / 2.0**n)
        d[:, 16:] = -d[:, :16]
        np.testing.assert_array_equal(audit._adjusted(d), 1)

    def test_invalid_capture(self):
        old, raw = _fixture()
        raw[1]["logits"][0, 1, 0, 0] += 1
        with self.assertRaises(ValueError):
            audit.decisions(old, raw)
        old, raw = _fixture()
        old["fixed"][1, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(old, raw)


if __name__ == "__main__":
    unittest.main()
