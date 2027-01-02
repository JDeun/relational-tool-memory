"""Exercise the complete twenty-stage audit with an in-memory CPU model."""

import unittest

import numpy as np
from rtm_repair_querybank_physical import ERRORS, physical
from rtm_repair_querybank_run import capture
from test_repair_reliant_run import Net, tok


def _fixture():
    index = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
    route = index[:, :2]
    order = 4 * (route @ np.array([2, 1]))[:, None] + np.arange(4)
    order[1::2] = order[1::2, [1, 0, 3, 2]]
    cross = np.zeros((128, 4, 4))
    cross[:, :, 0] = [0.9, -0.2, 0.7, -0.4]
    cross[::3, :, 0] = 1
    data = {
        "index": index,
        "historyIndex": np.array(list(np.ndindex(8, 2, 2, 2))),
        "history": ["H"] * 64,
        "route": route,
        "order": order,
        "receipt": np.tile([1, 1, -1, -1], 16),
        "variant": np.arange(64) % 2,
        "gram": np.tile(np.eye(4), (16, 4, 1, 1)),
        "cross": cross,
        "query": ["Q"] * 128,
        "description": np.full((8, 2), "op"),
        "intro": "ab",
        "context": "ab",
        "request": "ab",
        "tail": "ab",
    }
    return data, capture(Net(), tok, [1, 2], data, "cpu")


class QueryPhysical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.raw = _fixture()

    def test_measured_steps(self):
        errors = physical(self.data, self.raw)
        self.assertEqual(errors.shape, (11,))
        self.assertEqual(errors.dtype, np.float64)
        self.assertLess(errors.max(), 1e-7)
        for stage in (2, 4, 5, 7, 18, 19):
            self.assertTrue(self.raw["early"][stage].any())
        self.assertTrue(self.raw["caseDelta"][3].any())
        self.assertTrue(self.raw["lateDot"][11].any())
        changes = {}
        for key, stage in (("caseDot", 3), ("dot", 5), ("lateDot", 11)):
            changes[key] = self.raw[key].copy()
            where = (stage, *np.argwhere(changes[key][stage] != 0)[0])
            changes[key][where] += 5e-7
        measured = physical(self.data, self.raw | changes)
        for key in changes:
            self.assertAlmostEqual(measured[ERRORS.index(key)], 5e-7, delta=1e-7)

    def test_reject_malformed_markers_and_directions(self):
        for key, idx, amount in (
            ("positions", (1, 0, 0), 1),
            ("tokens", (0, 0), 1),
            ("historyTokens", (3, 1), 2),
            ("tagIds", (1,), 10),
            ("marker", (1, 0, 1, 0), 1),
            ("marker", (3, 0, 0, 1), 2),
            ("head", (0, 5), 0.01),
            ("gain", (1,), -0.2),
            ("axis", (0,), 1e-5),
            ("bank", (0, 1, 0), 1),
            ("hidden", (0, 0, 0, 0), 2),
            ("caseDelta", (3, 0, 0, 0), 2e-6),
            ("caseDot", (3, 1, 1, 0), 2e-6),
            ("caseDelta", (7, 1, 0, 1), 1e-13),
            ("lateDot", (2, 1, 1, 0), 1e-12),
            ("delta", (6, 1, 1, 0), 1e-12),
        ):
            with self.subTest(key=key, idx=idx), self.assertRaises(ValueError):
                bad = self.raw[key].copy()
                bad[idx] += amount
                physical(self.data, self.raw | {key: bad})

    def test_reject_each_stage(self):
        for stage in range(20):
            for key in (
                "labels",
                "early",
                "late",
                "dot",
                "lateDot",
                "delta",
                "lateDelta",
            ):
                with self.subTest(stage=stage, key=key), self.assertRaises(ValueError):
                    bad = self.raw[key].copy()
                    if key == "labels":
                        bad[stage, 33, 1, 0] *= -1
                    else:
                        bad[stage, 33, 1, 0] += 3e-6
                    physical(self.data, self.raw | {key: bad})

    def test_local_change_and_restoration(self):
        for key in ("part", "episode", "agree", "strength", "read", "weight"):
            for group in (2, 4):
                with self.subTest(key=key, group=group), self.assertRaises(ValueError):
                    bad = self.raw[key].copy()
                    row = (2 if key == "weight" else 16) * group
                    bad[18, row] += 0.1
                    physical(self.data, self.raw | {key: bad})
        for stage, row in ((18, 0), (18, 32), (19, 35)):
            with self.subTest(stage=stage, row=row), self.assertRaises(ValueError):
                bad = self.raw["logits"].copy()
                bad[stage, row] += 0.003
                physical(self.data, self.raw | {"logits": bad})
        # Even a small logit change may turn a tie into a definite choice.
        bad = self.raw["logits"].copy()
        bad[7, 0] = bad[18, 0] = bad[19, 0] = 0
        bad[19, 0, 0, 0] = 1e-5
        with self.assertRaises(ValueError):
            physical(self.data, self.raw | {"logits": bad})
