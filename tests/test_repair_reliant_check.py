"""Synthetic episode writes with a separately constructed late residual step."""

import unittest

import numpy as np
from rtm_repair_reliant_check import physical
from test_repair_tagbank_check import _toy


def _capture():
    data, raw = _toy()
    stage = [0, 1, 8, 8, 8, 8, 9, 10, 11, 12, 13, 14, 15]
    for key in ("labels", "marker", "delta", "dot"):
        raw[key] = raw[key][stage]
    raw["delta"][3] = raw["dot"][3] = 0
    rng = np.random.default_rng(711317)
    width = raw["bank"].shape[-1]
    head = rng.normal(size=(2, width)).astype("f")
    gain = rng.normal(size=width).astype("f")
    direction = (np.array([1.0, -1.0]) @ head) * gain
    axis = direction / np.sqrt(direction @ direction)
    strength = rng.uniform(-1, 1, (13, 128))
    strength[:3] = 0
    strength[3, :3] = [-1, 0, 1]
    strength[11] = np.where(data["index"][:, 0] == 2, strength[6], strength[5])
    strength[12] = strength[5]
    x = rng.normal(size=(13, 128, 2, width)).astype("f").astype(float)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    signed = np.stack([strength, -strength], axis=-1)
    y = (x + n * signed[..., None] * axis / 50).astype("f")
    step = (y - x) / n
    raw.update(
        head=head,
        gain=gain,
        axis=axis,
        strength=strength,
        lateDelta=np.linalg.norm(step, axis=-1, keepdims=True),
        lateDot=(step @ axis)[..., None],
    )
    return data, raw


class ReliantGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.raw = _capture()

    def test_separate_early_and_late_errors(self):
        error = physical(self.data, self.raw)
        self.assertEqual(error.shape, (4,))
        self.assertEqual(error.dtype, np.float64)
        self.assertLess(np.max(error), 1e-7)
        self.assertGreater(error[2], 0)
        changed = self.raw.copy()
        row = np.flatnonzero(self.data["index"][:, 0] == 6)[0]
        for key, adjustment in (("delta", 1e-6), ("dot", -0.5e-6)):
            changed[key] = self.raw[key].copy()
            changed[key][2, row, 1, 0] += adjustment
        changed["lateDelta"] = self.raw["lateDelta"].copy()
        changed["lateDelta"][3, 0, 0, 0] = 0.02 + 1.5e-6
        changed["lateDot"] = self.raw["lateDot"].copy()
        changed["lateDot"][3, 0, 0, 0] = -0.02 + 1.1e-6
        np.testing.assert_allclose(
            physical(self.data, changed), [1e-6, 0.5e-6, 1.5e-6, 1.1e-6], atol=1e-13
        )

    def test_check_each_early_condition(self):
        group2 = np.flatnonzero(self.data["index"][:, 0] == 2)[0]
        for stage in range(13):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                key = "delta" if stage % 2 else "dot"
                bad = self.raw[key].copy()
                bad[stage, group2, 1, 1] += 2.1e-6
                physical(self.data, {**self.raw, key: bad})

    def test_reject_mislabeled_or_inactive_edits(self):
        blank = np.argwhere(self.raw["labels"][9] == 0)[0]
        group2 = np.flatnonzero(self.data["index"][:, 0] == 2)[0]
        for key, pos, amount in (
            ("tokens", (2, 1), 1),
            ("historyTokens", (4, 2), 1),
            ("marker", (1, 5, 1, 3), 1),
            ("marker", (3, 2, 1, 0), 1),
            ("labels", (3, 0, 1, 2), 1),
            ("labels", (11, group2, 0, 3), -1),
            ("dot", (3, 1, 1, 2), 1e-10),
            ("delta", (9, *blank), 1e-10),
            ("strength", (1, 2), 1e-12),
            ("strength", (3, 2), 1e-12),
            ("strength", (4, 3), np.nan),
            ("lateDot", (3, 1, 0, 0), -1e-10),
            ("lateDelta", (2, 2, 1, 0), 1e-10),
            ("lateDot", (3, 2, 1, 0), 2.2e-6),
            ("lateDelta", (3, 2, 1, 0), 2.2e-6),
        ):
            with self.subTest(key=key, pos=pos), self.assertRaises(ValueError):
                bad = self.raw[key].copy()
                bad[pos] += amount
                physical(self.data, {**self.raw, key: bad})

    def test_answer_direction_and_measurement_shapes(self):
        for key, value in (
            ("axis", -self.raw["axis"]),
            ("axis", self.raw["axis"].astype("f")),
            ("gain", np.zeros_like(self.raw["gain"])),
            ("head", self.raw["head"][::-1]),
            ("lateDot", self.raw["lateDot"][:, :, ::-1]),
            ("lateDot", self.raw["lateDot"][..., 0]),
            ("lateDelta", self.raw["lateDelta"].astype("f")),
            ("lateDelta", -self.raw["lateDelta"]),
            ("bank", None),
            ("strength", self.raw["strength"].T),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                physical(self.data, {**self.raw, key: value})
