"""Synthetic alternate displays and colliding records for the R7616 replay."""

import unittest

import numpy as np
import rtm_repair_memoprobe_verify as audit


def _fixture():
    runs = np.array(
        [
            [[str((i // 4, j)), str((i, j, 0)), str((i, j, 1))] for j in range(3)]
            for i in range(32)
        ]
    )
    d = {"runs": runs, "testPhi": np.tile(np.eye(2), (32, 3, 1, 1))}
    off = np.zeros((1024, 2), np.float32)
    off[1::2, 1] = 3
    logits = np.broadcast_to(off, (8, 8, 5, 5, 1024, 2)).copy()
    for a, b in np.ndindex(8, 8):
        left, right = 1 - 2 * (a % 2), 1 - 2 * (b % 2)
        joint = (left + right) / 2
        r = logits[a, b, :, :, 1::2, 1]
        r[0] += np.array([joint, joint, joint, left, right])[:, None]
        r[1] += left
        r[2] -= left
        r[3] += right
        r[4] = left
    return d, [{"off": off, "logits": logits} for _ in range(2)]


class MemoProbeVerify(unittest.TestCase):
    def test_replay_cause_weights_and_direct_controls(self):
        d, raw = _fixture()
        z, y = audit.rebuild(d, raw)
        np.testing.assert_array_equal(z["pick"], 1)
        np.testing.assert_array_equal(z["full"], 1)
        row = z["actions"][0, 0, 0, 0, 1]
        np.testing.assert_array_equal(row[0], [0, 0, 0, 1, -1])
        np.testing.assert_array_equal(row[1], 1)
        np.testing.assert_array_equal(row[2], -1)
        np.testing.assert_array_equal(row[3], -1)
        np.testing.assert_array_equal(row[4], 1)
        causes = y["byCause"][0]
        np.testing.assert_allclose(causes[:, 0], [1, 0.75, 1])
        np.testing.assert_allclose(causes[:, 1], [1, 0.5, 0.5])
        np.testing.assert_allclose(causes[:, 5], 1)
        np.testing.assert_allclose(causes[:, 6], [1, 0.75, 0.75])
        np.testing.assert_allclose(causes[:, 11], causes[:, 0])
        np.testing.assert_allclose(causes[:, 12], 1)
        np.testing.assert_allclose(causes[:, 13:], 0.5)
        np.testing.assert_allclose(y["expected"][:, 0], 11 / 12)
        audit.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, dict(y, expected=y["expected"] + 0.001))
        z["pick"][0, 0, 0] = 0
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, y)

    def test_colliding_output_not_provider_index(self):
        d, raw = _fixture()
        pick, margin = audit._features(d)
        actions, full = audit._choices(raw)
        # No evidence from the angle edits, but a verified single record
        # identifies its parity. First-output collisions across all four
        # pairs leave half of the foreign first checks unchanged.
        actions[..., 1:3] = 0
        d["runs"][:, 0, 1:] = ["x", "y"]
        y = audit._scores(d, actions, full, pick, margin)
        np.testing.assert_array_equal(y["byCause"][0, :, 0], [0.5, 0.75, 0.875])
        np.testing.assert_array_equal(y["byCause"][0, :, 3], [0.5, 0.75, 0.75])
        np.testing.assert_array_equal(y["byCause"][0, :, 4], [0.5, 0.75, 1])
        np.testing.assert_array_equal(y["byCause"][0, :, 5], 1)

    def test_source_slot_and_max_similarity(self):
        phi = np.tile(np.eye(3)[:2], (32, 3, 1, 1))
        # Similarities are computed with the target query and the selected
        # record in the same group. Only the first record of slot five changes.
        phi[6, 0, 1] = [0, 0, 1]
        pick, margin = audit._features({"testPhi": phi})
        np.testing.assert_array_equal(pick[4:8, 5, :], 2)
        np.testing.assert_array_equal(pick[:4], 1)
        np.testing.assert_array_equal(pick[8:], 1)
        np.testing.assert_array_equal(margin[4, 0, 5], 0)
        phi[7, 1, 1] = [0, 0, 1]
        phi[6, 0, 1] = [1e-12, 0, 1]
        self.assertEqual(audit._features({"testPhi": phi})[0][4, 5, 7], 1)
        phi[6, 0, 1] = [1.1e-12, 0, 1]
        self.assertEqual(audit._features({"testPhi": phi})[0][4, 5, 7], 0)

    def test_response_rows_and_intervention_indices(self):
        _, raw = _fixture()
        raw[1] = {"off": raw[0]["off"], "logits": raw[0]["logits"].copy()}
        item, lang, m, slip = 19, 1, 1, 0
        row = 32 * item + 16 * lang + 12 * m + 2 * slip
        raw[1]["logits"][7, 4, 2, 3, row, 0] -= 2
        raw[1]["logits"][2, 0, 4, 1, row + 1, 1] = 1e-12
        actions, _ = audit._choices(raw)
        np.testing.assert_array_equal(
            np.argwhere(actions[1] != actions[0]),
            [[item, 6, 2, 0, 4, 1], [item, 6, 7, 4, 2, 3]],
        )
        self.assertEqual(actions[1, item, 6, 2, 0, 4, 1], 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            audit._features({"testPhi": np.zeros((2, 3, 2, 1))})
        with self.assertRaises(ValueError):
            audit._choices([])


if __name__ == "__main__":
    unittest.main()
