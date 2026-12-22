"""Two-stream hand-constructed approval, transition and percentile cases."""

import unittest

import numpy as np
from rtm_repair_memoquotaaudit_verify import verify
from test_repair_memoquotaaudit_check import synthetic


def fixture():
    audit, posterior, shared, choices = synthetic()
    kind = np.arange(2)
    state = np.array([[[0, 0], [1, 1], [1, 1]], [[0, 1], [0, 0], [0, 0]]])
    mode = np.tile(np.arange(4), (2, 3, 2))
    public = np.zeros((2, 3, 8, 6), int)
    public[..., 0] = np.repeat([0, 1], 4)
    public[..., 1] = np.arange(8) % 2
    public[..., 4] = mode > 0
    public[..., 5] = mode != 1

    # Every four rows have the same action targets in order. Start with
    # suboptimal but accepted amount one and overwrite each designed win.
    good = np.zeros((2, 3, 8, 6, 3), bool)
    good[:, :, :4, 0, :] = True
    good[:, :, :6, 2, :] = True
    good[:, 1, :, 3, :] = True
    good[:, :, :4, 4, :] = True
    good[:, :, :, 5, 0] = True
    good[0, :, :, 5, 1] = True
    good[:, :, :2, 5, 2] = True
    actions = np.zeros((*good.shape, 2), int)
    actions[..., 1] = 1
    targets = np.tile([[0, 8], [0, 8], [0, 6], [1, 7]], (2, 1))
    actions[good] = np.broadcast_to(targets[:, None, None, :], actions.shape)[good]
    # Preferred lane in mode 1 is slate, capped at four.
    actions[:, :, 1, 1] = [1, 5]
    approved = np.ones_like(good)
    approved[:, :, 1, 1] = False

    x = {
        "audit": audit,
        "posterior": posterior,
        "shared": shared,
        "choices": choices,
        "public": public,
        "actions": actions,
    }
    per = good.mean((1, 2))
    diff = np.array(
        [
            [[0.5, 1, 0.25, 0.75, 0.5], [0.5, 1, 0.25, 0.75, 0.5]],
            [[0.5, 1, 0.25, 0.75, 0.5], [-0.5, 0, -0.75, -0.25, -0.5]],
        ]
    )
    # With two streams each endpoint receives about one quarter of draws.
    lower, upper = diff.min(0), diff.max(0)
    changed = np.concatenate((good[0, 1], good[1, 1, 4:]))
    same = np.concatenate((good[0, 2], good[1, 1, :4], good[1, 2]))
    z = {
        "kind": kind,
        "state": state,
        "mode": mode,
        "auditMode": np.array([[3, 3], [2, 3]]),
        "approved": approved,
        "correct": good,
        "accuracy": per.mean(0),
        "approval": approved.mean((0, 1, 2)),
        "byKind": per,
        "byChange": np.stack([same.mean(0), changed.mean(0)]),
        "usage": np.array(
            [
                np.bincount(column + 1, minlength=3) / 12
                for column in choices.reshape(-1, 6).T
            ]
        ),
        "differences": diff,
        "delta": diff.mean(0),
        "interval": np.stack([lower, upper], -1),
        "pass": np.array([True, False]),
        "internal": np.array([True, False]),
    }
    return x, z


class TestAuditReplay(unittest.TestCase):
    def test_full_metrics(self):
        x, z = fixture()
        out = verify(x, z)
        self.assertEqual(set(out), z.keys() - {"state", "kind", "mode", "auditMode"})
        np.testing.assert_array_equal(out["pass"], [True, False])
        np.testing.assert_array_equal(out["internal"], [True, False])

    def test_invalid_public_or_hidden_observations(self):
        for key, index in (
            ("state", (0, 0, 1)),
            ("mode", (1, 0, 0)),
            ("auditMode", (1, 0)),
            ("public", (1, 1, 1, 4)),
            ("choices", (0, 0, 0, 1)),
            ("shared", (1, 1)),
        ):
            x, z = fixture()
            value = x[key] if key in x else z[key]
            value[index] = (5 if key == "auditMode" else 1) - value[index]
            if key == "shared":
                value[index] = 0
            with self.subTest(field=key), self.assertRaises(AssertionError):
                verify(x, z)

    def test_corrupted_summary_or_controls(self):
        for name in (
            "approved",
            "correct",
            "accuracy",
            "byKind",
            "byChange",
            "usage",
            "differences",
            "interval",
            "pass",
            "internal",
        ):
            x, z = fixture()
            z[name].flat[0] = 0 if z[name].flat[0] else 1
            with self.subTest(field=name), self.assertRaises(AssertionError):
                verify(x, z)
        x, z = fixture()
        x["actions"][0, 0, 0, 0, 0, 1] = 0
        with self.assertRaises(ValueError):
            verify(x, z)


if __name__ == "__main__":
    unittest.main()
