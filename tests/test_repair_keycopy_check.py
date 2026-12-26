"""R7404. Synthetic variable-length objects, traces, and restored logits."""

import unittest

import numpy as np
from rtm_repair_keycopy_check import physical


def _fixture():
    tags = [100, 101, 102, 103]
    ids = np.full((5, 320, 15), -1, int)
    loc, lengths = [], []
    for row in range(320):
        left, right = [12], [42, 43, 44]
        if row % 4 >= 2:
            left, right = right, left
        prefix = [8] + left + [9] + right + [10]
        suffix = [11] * (3 + row % 3)
        boxes = [[100, 100, 101], [100, 100, 102], [100, 100, 103]]
        names = [[100] * (3 - len(x)) + x for x in (left, right)]
        for arm, contents in enumerate([boxes[0], *names, *boxes[1:]]):
            tokens = prefix + contents + suffix
            ids[arm, row, : len(tokens)] = tokens
        loc.append([1, len(left), 2 + len(left), len(right), len(prefix) + 3])
        lengths.append(len(tokens))
    checks = np.zeros((25, 320, 3), np.float32)
    for layer, scale, key in np.ndindex(3, 3, 2):
        stage = 3 + 6 * layer + 2 * scale + key
        diff = layer + key + np.linspace(1, 2, 320)
        checks[stage, :, 0] = diff
        checks[stage, :, 1] = diff * (scale + 1) / 2
        checks[stage, :, 2] = 1e-7
    checks[21:23] = checks[[18, 17]]
    return {
        "tags": np.array(tags),
        "loc": np.array(loc),
        "tokens": np.array(lengths),
        "inputs": ids,
        "checks": checks,
        "levels": np.array([1, 5, 8]),
        "shared": np.array(9),
        "logits": np.zeros((25, 320, 2), np.float32),
        "ordinaryFirst": np.arange(24),
        "ordinaryLast": np.arange(24),
        "ordinaryError": np.zeros(24),
    }


class KeyCopyCheck(unittest.TestCase):
    def test_replay_order_and_vote_thresholds(self):
        r = _fixture()
        np.testing.assert_array_equal(physical(r), np.zeros(6))
        r["logits"][18, 0, 0] = 1
        r["logits"][21, 0, 0] = -1
        r["logits"][22, 2:5:2, 1] = 3
        r["logits"][22, 6, 0] = 1e-13
        r["ordinaryLast"][:3] += 1
        r["ordinaryError"][1] = 4e-6
        np.testing.assert_allclose(physical(r), [2, 3, 1, 2, 4e-6, 3])

    def test_changed_name_number_destination_and_padding(self):
        r = _fixture()
        for arm, column in ((0, 7), (1, 7), (1, 9), (2, 8), (3, 9), (4, 10), (4, 14)):
            bad = r["inputs"].copy()
            bad[arm, 0, column] = 88
            with self.assertRaises(ValueError):
                physical({**r, "inputs": bad})
        for location in (
            [1, 2, 2, 3, 10],
            [1, 1, 3, 3, 8],
            [1, 1, 3, 3, 13],
            [0, 1, 3, 3, 10],
        ):
            bad = r["loc"].copy()
            bad[0] = location
            with self.assertRaises(ValueError):
                physical({**r, "loc": bad})

    def test_invalid_or_absent_copy(self):
        r = _fixture()
        for stage, trace in (
            (0, [1, 1, 0]),
            (24, [1, 1, 0]),
            (4, [0, 0, 0]),
            (17, [1, 2, 0]),
            (18, [1, 1, 2e-5]),
            (21, [1, 1, 0]),
            (22, [1, np.nan, 0]),
        ):
            bad = r["checks"].copy()
            bad[stage, 123] = trace
            with self.assertRaises(ValueError):
                physical({**r, "checks": bad})
        bad = r["checks"].copy()
        bad[3, 0, :2] *= 2
        with self.assertRaises(ValueError):
            physical({**r, "checks": bad})

    def test_invalid_shared_layer_or_ordinary_panel(self):
        r = _fixture()
        for key, bad in (
            ("shared", 8),
            ("levels", [1, 5, 5]),
            ("ordinaryFirst", np.arange(23)),
            ("ordinaryError", np.full(24, np.nan)),
        ):
            with self.assertRaises(ValueError):
                physical({**r, key: bad})
