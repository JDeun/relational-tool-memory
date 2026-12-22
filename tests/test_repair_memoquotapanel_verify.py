"""Hand-graded timing effects under three synthetic initializations."""

import unittest

import numpy as np
from rtm_repair_memoquotapanel_verify import _gates, verify
from test_repair_memoquotanow_verify import synthetic


def fixture():
    x, truth = synthetic()
    z = {key: truth[key] for key in ("kind", "state", "mode", "auditMode")}
    wins = np.array([[[1, 0], [1, 0]], [[1, 1], [0, 0]], [[0, 1], [0, 1]]], dtype=bool)
    # In every four-row transport block both ambiguous inputs have zero
    # flag and past. Choosing either six or seven solves exactly one of them.
    targets = np.tile([[0, 8], [0, 8], [0, 6], [1, 7]], (2, 3, 2, 1))
    direct = np.repeat(targets[..., None, :], 6, axis=-2)
    for stream, tick, transport in np.ndindex(2, 3, 2):
        choice = x["now_choices"][stream, tick, transport]
        rows = slice(4 * transport + 2, 4 * transport + 4)
        direct[stream, tick, rows, :, 1] = np.where(choice < 0, 7, 6)
    x["direct"] = direct
    x["off"] = np.stack([targets, targets])
    x["off"][0, ..., 1] = 1
    actions = np.broadcast_to(targets[..., None, :], (3, 2, 2, 2, 3, 8, 4, 2)).copy()
    actions[..., 2, 1] = 1
    actions[wins, :, 1, :, 0, 1] = 1
    x["actions"] = actions
    del x["now_actions"]
    accuracy = np.ones((3, 2, 2, 4))
    accuracy[..., 2] = 0
    switched = accuracy.copy()
    accuracy[wins, 0] = 2 / 3
    switched[wins, 0] = 0
    z.update(
        accuracy=accuracy,
        switched=switched,
        direct=np.full(6, 0.75),
        off=np.array([0.0, 1.0]),
        gain=wins / 3,
        recovery=wins.astype(float),
        stable=np.array([[True, True], [False, False]]),
        internal=np.ones_like(wins),
    )
    z["pass"] = wins
    return x, z


class TestPanelReplay(unittest.TestCase):
    def test_across_orders_and_models(self):
        x, z = fixture()
        result = verify(x, z)
        self.assertEqual(set(result), z.keys() - {"kind", "state", "mode", "auditMode"})
        np.testing.assert_array_equal(result["stable"], [[True, True], [False, False]])

    def test_reject_changed_sources_and_summaries(self):
        for key in ("direct", "now_choices", "shared", "actions"):
            x, z = fixture()
            if key == "actions":
                x[key][1, 0, 1, 0, -1, 0, 1, 1] = 1
            else:
                x[key].flat[0] = 0 if x[key].flat[0] else 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verify(x, z)
        for key in ("gain", "switched", "accuracy", "off", "internal", "stable"):
            x, z = fixture()
            z[key].flat[0] = 1 if not z[key].flat[0] else 0
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verify(x, z)

    def test_timing_and_direct_are_separate(self):
        accuracy = np.tile([0.0, 0.01, 0.01, 0.0], (3, 2, 2, 1))
        switched = np.tile([0.0, 0.05, 0.0, 0.0], (3, 2, 2, 1))
        direct = np.zeros(6)
        result = _gates(accuracy, switched, direct)
        self.assertTrue(result["pass"].all())
        self.assertFalse(result["internal"].any())
        accuracy[0, 0, 0, 2] += 0.001
        accuracy[1, 0, 0, 0] += 0.001
        switched[2, 0, 0, 1] -= 0.001
        accuracy[:, 1, 1, 1] = 0.5
        direct[4] = 0.48
        result = _gates(accuracy, switched, direct)
        self.assertFalse(result["pass"][:, 0, 0].any())
        self.assertTrue(result["internal"][:, 1, 1].all())
        direct[5] = 0.481
        self.assertFalse(_gates(accuracy, switched, direct)["internal"].any())


if __name__ == "__main__":
    unittest.main()
