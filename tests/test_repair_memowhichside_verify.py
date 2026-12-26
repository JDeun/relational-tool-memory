"""R7785. Explicit four-world changes, independent ties and selection timing."""

import unittest

import numpy as np
import rtm_repair_memowhichside_verify as v


def _blank():
    return {"vote": np.zeros((2, 4, 1024, 37), np.int8)}, {
        "vote": np.zeros((2, 4, 1024, 2, 8), np.int8),
        "margins": np.zeros((2, 4, 1024, 2, 8)),
    }


def _signs():
    rows = np.array(list(np.ndindex(64, 2, 2, 2, 2)))
    worlds = np.array(list(np.ndindex(2, 2)))
    targets = 1 - 2 * (worlds[:, None, :] ^ rows[None, :, 2:4])
    joint = np.prod(targets, axis=-1) * (1 - 2 * rows[:, 4])
    return targets, joint


def _oracle(ref, d):
    targets, joint = _signs()
    counts = np.zeros((2, 16, 5, 6, 5))
    order = np.zeros((2, 4, 1024, 5, 4), np.int8)
    for w in range(4):
        for i, (own, old) in enumerate(((0, 1), (1, 0), (2, 3), (4, 5), (6, 3))):
            margin = abs(d["margins"][:, w, :, :, own])
            changed = d["vote"][:, w, :, :, own] != d["vote"][:, w, :, :, old]
            choice = order[:, w, :, i]
            choice[..., 1] = np.sign(margin[:, :, 0] - margin[:, :, 1])
            choice[..., 2] = -choice[..., 1]
            choice[..., 3] = np.where(
                changed[:, :, 0] == changed[:, :, 1],
                0,
                np.where(changed[:, :, 0], 1, -1),
            )
            for error, prob in enumerate((9, 3, 3, 1)):
                actual = w ^ error
                for check in range(4):
                    read = w ^ (check & error)
                    side = d["vote"][:, read, :, :, own]
                    points = (side == targets[actual]) + 0.5 * (side == 0)
                    both = points.prod(-1)
                    neither = (1 - points).prod(-1)
                    s = ref["vote"][:, read, :, 0]
                    correct = (s == joint[actual]) + 0.5 * (s == 0)
                    score = np.stack(
                        (points.mean(-1), both, neither, both + neither, correct),
                        axis=-1,
                    )
                    if check in (0, 3):
                        counts[:, :, i, 0 if check == 0 else 5] += prob * score.reshape(
                            2, 16, 64, 5
                        ).sum(2)
                    else:
                        chance = 0.5 + (0.5 if check == 2 else -0.5) * choice
                        weighted = score[:, :, None, :] * chance[..., None]
                        counts[:, :, i, 1:5] += prob * weighted.reshape(
                            2, 16, 64, 4, 5
                        ).sum(2)
    groups = counts / (4 * 16 * 64)
    return {"order": order}, {"groups": groups, "overall": groups.mean(1)}


class TestWhichSideVerify(unittest.TestCase):
    def test_brute_force_world_and_policy_oracle(self):
        ref, d = _blank()
        rng = np.random.default_rng(7785)
        d["margins"][:] = rng.integers(-3, 4, size=d["margins"].shape)
        d["vote"][:] = np.sign(d["margins"])
        ref["vote"][:] = rng.integers(-1, 2, size=ref["vote"].shape)
        z, y = _oracle(ref, d)
        result = v.verify(ref, d, z, y)
        for k in y:
            np.testing.assert_array_equal(result[k], y[k])

    def test_perfect_single_readers_and_joint_ties(self):
        ref, d = _blank()
        side, joint = _signs()
        d["vote"][..., 0] = side
        d["margins"][..., 0] = side
        order, y = v.reconstruct(ref, d)
        np.testing.assert_array_equal(order, 0)
        overall = y["overall"][0]
        np.testing.assert_array_equal(overall[0, 0], [0.75, 0.5625, 0.0625, 0.625, 0.5])
        np.testing.assert_array_equal(overall[0, 1], [0.875, 0.75, 0, 0.75, 0.5])
        np.testing.assert_array_equal(overall[0, 5], [1, 1, 0, 1, 0.5])
        np.testing.assert_array_equal(overall[1, 5], [0.5, 0.25, 0.25, 0.5, 0.5])
        # A real joint readout can disagree with the product of both correct decisions.
        ref["vote"][..., 0] = -joint
        _, changed = v.reconstruct(ref, d)
        np.testing.assert_array_equal(
            changed["overall"][0, 0, :, 4], [0.375, 0.25, 0.25, 0.25, 0.25, 0.0]
        )

    def test_order_uses_only_observed_world(self):
        ref, d = _blank()
        d["margins"][0, 0, 0, :, 0] = (1.0, -np.nextafter(1.0, 2.0))
        d["vote"][:] = np.sign(d["margins"])
        d["vote"][0, 0, 0, 1, 1] = -1
        order, _ = v.reconstruct(ref, d)
        np.testing.assert_array_equal(order[0, 0, 0, 0], [0, -1, 1, 1])
        d["margins"][:, 1:] = 20.0
        d["vote"][:, 1:] = 1
        new, _ = v.reconstruct(ref, d)
        np.testing.assert_array_equal(order[:, 0], new[:, 0])

    def test_bad_layout_and_changed_controls(self):
        ref, d = _blank()
        order, y = v.reconstruct(ref, d)
        z = {"order": order}
        with self.assertRaises(AssertionError):
            v.verify(ref, d, z, dict(y, groups=y["groups"] + 0.01))
        order[1, 2, 23, 4, 1] = -1
        with self.assertRaises(AssertionError):
            v.verify(ref, d, z, y)
        with self.assertRaises(ValueError):
            v.reconstruct({"vote": ref["vote"][..., :36]}, d)
        d["margins"][0, 0, 0, 1, 2] = np.inf
        with self.assertRaises(ValueError):
            v.reconstruct(ref, d)
