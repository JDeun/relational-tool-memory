"""Synthetic bounds on switching among paired display decisions."""

import unittest

import numpy as np
import rtm_repair_memolimit_verify as audit


def _fixture():
    gate = np.zeros((2, 32, 2, 2, 2), dtype=bool)
    gate[0] = np.eye(2, dtype=bool)
    x = np.zeros((13, 2, 1024, 2))
    display = x.reshape(13, 2, 32, 2, 2, 2, 2, 2, 2)
    sign = np.array([1, -1])
    # The slip drives the final choice, but the signed write follows the world.
    display[0, ..., 0] = 3 * sign[:, None] * sign
    display[4, ..., 0] = sign.reshape(2, 1, 1, 1, 1, 1, 1) * sign
    display[1] = display[0] + display[4]
    return {"gate": gate}, [{"logits": x}, {"logits": x.copy()}]


class MemoLimitVerify(unittest.TestCase):
    def test_conditional_and_known_function(self):
        d, raw = _fixture()
        z = audit.decisions(d, raw)
        np.testing.assert_array_equal(z["choice"][0, 0, 0, 0, 0, 1, 0], [1, 1, -1, -1])
        expected = {
            "accuracy": np.array(
                [[[1, 1, 0.75], [1, 1, 0.5]], [[0.75, 0.75, 0.75], [1, 1, 0.5]]]
            ),
            "distance": np.zeros((2, 2)),
            "oracleGain": np.zeros((2, 2, 2)),
            "certified": np.array([[1024, 512], [1024, 512]]),
            "ceiling": np.array([True, True]),
        }
        y = audit.verify(d, raw, z, expected)
        np.testing.assert_array_equal(y["accuracy"], expected["accuracy"])
        changed = {**expected, "distance": np.ones((2, 2))}
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, changed)

    def test_opposite_direction_and_off_gate(self):
        d, raw = _fixture()
        for r in raw:
            r["logits"][4] *= -1
        z = audit.decisions(d, raw)
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["distance"], [[0.5, 1], [0, 1]])
        np.testing.assert_array_equal(y["oracleGain"][..., 0], y["distance"])
        np.testing.assert_array_equal(y["certified"], [[512, 0], [1024, 0]])
        np.testing.assert_array_equal(y["ceiling"], [False, True])
        np.testing.assert_array_equal(y["accuracy"][:, 1], [[0, 1, 0.5]] * 2)

    def test_ties_and_third_oracle(self):
        d, raw = _fixture()
        for r in raw:
            x = r["logits"]
            x[4] = 0
            x[1] = x[0]
        z = audit.decisions(d, raw)
        y = audit.rebuild(z)
        np.testing.assert_array_equal(z["certified"], False)
        np.testing.assert_array_equal(y["distance"], 0)
        np.testing.assert_array_equal(y["oracleGain"][..., 0], 0)
        np.testing.assert_array_equal(
            y["oracleGain"][..., 1], [[0.125, 0.25], [0, 0.25]]
        )

    def test_display_threshold_is_not_paired_threshold(self):
        d, raw = _fixture()
        x = raw[0]["logits"]
        x[4, 0, :2, 0] = [1e-12, -1e-12]
        x[4, 0, 2:4, 0] = [1.01e-12, -1.01e-12]
        x[4, 0, 4:6, 0] = [2.0, 1.0]
        z = audit.decisions(d, raw)
        np.testing.assert_array_equal(
            z["certified"][0].reshape(-1, 2)[:3, 0], [False, True, False]
        )
        np.testing.assert_array_equal(z["choice"][0].reshape(-1, 2, 4)[:3, 0, :2], 1)

    def test_half_vote_crosses_two_percent(self):
        d, raw = _fixture()
        d["gate"][:] = True
        z = audit.decisions(d, raw)
        for m in range(2):
            rows = z["choice"][m].reshape(-1, 4)
            rows[:20, 0] *= -1
            if m:
                rows[20, 0] = 0
            z["certified"][m].flat[: 20 + m] = False
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["distance"][:, 0], np.array([20, 20.5]) / 1024)
        np.testing.assert_array_equal(y["ceiling"], [True, False])


if __name__ == "__main__":
    unittest.main()
