"""Replay the R7108 control table with synthetic features and no model outputs."""

import unittest

import numpy as np
import rtm_repair_reliant_audit as verify


def fixture():
    rng = np.random.default_rng(711301)
    route = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)[rng.permutation(128)]
    slot = 2 * route[:, 0] + route[:, 1]
    order = np.array([4 * s + rng.permutation(4) for s in slot])
    history = np.array(list(np.ndindex(8, 2, 2, 2)))
    signs = 1 - 2 * history[:, 2]
    # Channel 0 transfers reliably, channel 1 reverses across variants,
    # channel 2 is constant, channel 3 transfers in the opposite query direction.
    features = np.array(
        [[1, 1, -1, -1], [1, -1, -1, 1], [1, 1, 1, 1], [1, 1, -1, -1]], float
    )
    query = np.array([0.75, 0.25, 1, -0.25])
    data = {
        "index": route,
        "historyIndex": history,
        "order": order,
        "receipt": signs,
        "gram": np.tile(features[:, :, None] * features[:, None, :], (16, 1, 1, 1)),
        "cross": np.tile(query[:, None] * features, (128, 1, 1)),
    }
    # Explicit coordinates projected using one-dimensional prototypes.
    states = np.array(
        [
            [0.75, 0, 0, -0.25],
            [-0.75, 0, 0, 0.25],
            [0, -0.25, 0, 0],
            [0, 0.25, 0, 0],
            [0.75, -0.25, 0, -0.25],
            [0.75, 0.25, 0, -0.25],
        ]
    )
    state = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 0, 0])
    read = np.repeat(states[state, None], 128, axis=1)
    read[:3] = 0
    read[11, slot // 2 == 2] = states[1]
    weights = np.zeros((13, 16, 4))
    weights[[3, 4, 5, 6, 11, 12]] = [4, 0, 0, 4]
    weights[[7, 8]] = [0, 4, 0, 0]
    signal = np.repeat(
        np.array(
            [0, 0, 0, 0.125, 0, 0.125, -0.125, -1, 1, 0.0625, 0.1875, 0.125, 0.125]
        )[:, None],
        128,
        axis=1,
    )
    signal[11, slot // 2 == 2] = -0.125
    p = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])[order % 4]
    h = np.concatenate([p, np.broadcast_to([4, -3], (128, 1, 2))], axis=1)
    logits = np.zeros((13, 128, 2, 2))
    logits[0, :, 1, 0] = 0.5
    logits[1, :, 0, 1] = 2
    logits[2, :, 1, 0] = 8
    logits[3, :, 1, 1] = 0.3
    logits[5:11, :, 0, 0] = np.array([1, -1, 0, 1, 0, -1])[:, None]
    raw = {
        "hidden": np.stack([h, h * 9], axis=1).astype(np.float32),
        "logits": logits,
        "read": read,
        "weight": weights,
        "strength": signal,
    }
    return data, raw


class ReliantAuditTest(unittest.TestCase):
    def test_table_and_masked_states(self):
        data, raw = fixture()
        choices, damaged, errors = verify.audit(data, raw)
        expected = [
            -1,
            -1,
            -1,
            1,
            0,
            1,  # six backbone stages
            1,
            0,
            0,
            -1,  # four string channels
            0,
            1,
            0,
            1,
            0,
            1,
            0,
            1,  # vote, alternatives and hybrid
            1,
            1,  # hidden comparisons
            -1,
            0,
            1,
            1,
            -1,
            -1,
            0,
            1,
            -1,
            -1,
            -1,
            0,
        ]
        np.testing.assert_array_equal(
            choices, np.repeat(np.array(expected)[:, None], 128, axis=1)
        )
        states = np.array(
            [
                [1, 0, 1, 0, 1],
                [-1, 0, -1, 0, -1],
                [0, -1, -1, -1, -1],
                [1, 1, 1, 1, 1],
                [0, -1, 1, 0, 1],
                [-1, 1, 1, 0, 1],
            ]
        )
        np.testing.assert_array_equal(
            damaged, np.repeat(states[:, :, None], 128, axis=2)
        )
        np.testing.assert_array_equal(errors, np.zeros(3))

    def test_cutoffs_and_ties(self):
        x = np.array(
            [[[1.0, -1, 1.0, 0.3], [0.5, -0.75, 0, 0.125], [0.25, 0, 0, -0.25]]]
        )
        w = np.array([[[0.0, 2, 0, 0], [1.0, 2, 0, 0], [0, 0, 0, 0]]])
        z, u, c = verify._decide(x, w)
        np.testing.assert_array_equal(z, [[2, 1, 0]])
        np.testing.assert_allclose(u, [[0.5, -1 / 3, 0]])
        np.testing.assert_array_equal(c[0, :, 1], [1, -1, -1, 1, 1, -1, -1, -1])
        np.testing.assert_array_equal(
            verify._vote(np.array([-1e-12, 1e-12, 1.1e-12])), [0, 0, 1]
        )

    def test_constant_centers(self):
        data, raw = fixture()
        data["gram"].fill(1)
        raw["hidden"].fill(1)
        for key in ("read", "weight", "strength"):
            raw[key].fill(0)
        clean, _, _ = verify.audit(data, raw)
        np.testing.assert_array_equal(clean[6:20], 0)

    def test_reject_wrong_traces(self):
        data, raw = fixture()
        for key, stage, change in (
            ("weight", 5, 1e-14),
            ("read", 8, 1.1e-8),
            ("strength", 4, 1.1e-8),
            ("strength", 11, 0.5),
            ("read", 1, 1e-15),
            ("weight", 9, 1),
        ):
            changed = raw[key].copy()
            changed[stage] += change
            with (
                self.subTest(key=key, stage=stage),
                self.assertRaisesRegex(ValueError, key),
            ):
                verify.audit(data, dict(raw, **{key: changed}))

    def test_route_and_variant_integrity(self):
        data, raw = fixture()
        for key in ("order", "receipt", "historyIndex", "index"):
            value = data[key].copy()
            if key == "historyIndex":
                value[0, 3] = 1
            else:
                value.flat[0] = 1000
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.audit(dict(data, **{key: value}), raw)
