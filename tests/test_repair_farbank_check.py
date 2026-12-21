"""Check single-support inversions without assuming that votes reverse."""

import unittest

import numpy as np
from rtm_repair_farbank_check import audit
from test_repair_reliant_audit import fixture
from test_repair_reliant_check import _capture


def _extended():
    data, raw = _capture()
    source, memory = fixture()
    data.update(gram=source["gram"], cross=source["cross"])
    for key in ("logits", "read", "weight", "strength"):
        raw[key] = memory[key]
    local = data["index"][:, 0] == 2
    for key in ("read", "strength"):
        raw[key][11] = raw[key][5]
        raw[key][11, local] *= -1
    for key in (
        "logits",
        "read",
        "weight",
        "strength",
        "labels",
        "marker",
        "delta",
        "dot",
    ):
        raw[key] = raw[key][[*range(13), 9, 10, 5]]
    for key in ("read", "strength", "labels"):
        raw[key][13:15] *= -1
    # Reconstruct the two inverted writes from the isolated negative tag,
    # leaving both physical fields zero at each omitted historical position.
    bank = raw["bank"].astype(float)
    before = raw["hidden"][:, :, :4].astype(float)
    length = np.square(before).sum(-1)
    for stage in (13, 14):
        tag = np.choose(raw["labels"][stage] + 1, [2, 0, 1])
        episode = data["order"][:, None]
        table = bank[episode]
        step = bank[episode, tag] - table[..., 0, :]
        change = (before + step).astype("f") - before
        raw["delta"][stage] = np.sqrt(np.square(change).sum(-1)) / np.sqrt(length)
        contrast = table[..., 1, :] - table[..., 2, :]
        raw["dot"][stage] = np.sum(change * contrast, axis=-1) / length
    signed = raw["strength"] / 50
    raw["lateDot"] = np.stack([signed, -signed], axis=2)[..., None]
    raw["lateDelta"] = np.abs(raw["lateDot"])
    raw["logits"][13:15] = np.array([[[1, 0], [0, 1]], [[3, 1], [8, 0]]])[:, None]
    raw["logits"][13, 7] = [[0, 1e-12], [0, 0]]
    return data, raw


class FarBankCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.raw = _extended()

    def test_replay_and_measured_extra_choices(self):
        before = {key: x.copy() for key, x in self.raw.items()}
        clean, damaged, reads, writes, extra, restore = audit(self.data, self.raw)
        for item, shape in (
            (clean, (32, 128)),
            (damaged, (6, 5, 128)),
            (extra, (2, 128)),
        ):
            self.assertEqual(item.shape, shape)
            self.assertEqual(item.dtype, np.int8)
        np.testing.assert_array_equal(clean[5], 1)
        np.testing.assert_array_equal(damaged[4, 0], 0)
        np.testing.assert_array_equal(extra[1], -1)
        np.testing.assert_array_equal(np.delete(extra[0], 7), 1)
        self.assertEqual(extra[0, 7], 0)
        np.testing.assert_allclose(reads, np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(writes, np.zeros(4), atol=1e-12)
        np.testing.assert_array_equal(restore, [0, 0])
        for key, original in before.items():
            np.testing.assert_array_equal(self.raw[key], original)

    def test_largest_errors_and_real_restoration_drift(self):
        raw = {key: x.copy() for key, x in self.raw.items()}
        row = np.flatnonzero(self.data["index"][:, 0] == 3)[0]
        slot = np.flatnonzero(raw["labels"][13, row, 0])[0]
        raw["delta"][13, row, 0, slot] += 1e-6
        raw["dot"][15, row, 1, slot] -= 1.5e-6
        raw["lateDelta"][14, row, 0] += 1.1e-6
        raw["lateDot"][15, row, 1] += 1.3e-6
        raw["read"][14, row, 2] += 5e-9
        raw["logits"][15, :3, 0, 0] = [-2, 0, 0.2]
        _, _, reads, writes, _, restore = audit(self.data, raw)
        np.testing.assert_allclose(reads, [5e-9, 0, 0], atol=1e-12)
        np.testing.assert_allclose(writes, [1e-6, 1.5e-6, 1.1e-6, 1.3e-6], atol=1e-12)
        np.testing.assert_array_equal(restore, [3, 2])

    def test_corrupted_extra_fields(self):
        for stage in (13, 14, 15):
            for key in (
                "labels",
                "marker",
                "delta",
                "dot",
                "lateDelta",
                "lateDot",
                "strength",
                "read",
                "weight",
                "logits",
            ):
                changed = self.raw[key].copy()
                changed[stage].flat[0] += np.nan if key == "logits" else 1
                with self.subTest(stage=stage, key=key), self.assertRaises(ValueError):
                    audit(self.data, {**self.raw, key: changed})

    def test_omitted_corruption_cannot_cancel_other_measurement(self):
        wrong = self.raw["dot"].copy()
        wrong[13, 3, 0, 0] += 0.5
        wrong[14, 3, 0, 0] -= 0.5
        with self.assertRaises(ValueError):
            audit(self.data, dict(self.raw, dot=wrong))

    def test_missing_stages(self):
        for key in ("logits", "weight", "labels", "lateDelta", "read", "dot"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(self.data, {**self.raw, key: self.raw[key][:15]})
