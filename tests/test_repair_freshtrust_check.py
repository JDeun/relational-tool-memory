"""Synthetic R7137 traces with known directions and distinct learned/old signals."""

import unittest

import numpy as np
import rtm_repair_farbank_check as paired
from rtm_repair_freshtrust_check import audit
from test_repair_farbank_check import _extended


def _fixture():
    data, base = _extended()
    old = paired.audit(data, base)
    data["beta"] = np.array([-1, 0.5, 0.2, 0.3, *np.linspace(-0.12, 0.09, 16)])
    raw = dict(base)
    for key in paired._STAGED:
        raw[key] = base[key][[*range(16), 5, 3, 5]]
    # The four scalar channels in _extended have identical, opposite, null
    # and identical directions. A, D and K coincide on these synthetic sites.
    direction = np.array([1, -1, 0, 1])
    for stage in (3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18):
        x = raw["read"][stage]
        support = len(np.unique(raw["labels"][stage, 0, 0])) == 2
        orientation = (-1 if stage in (7, 8) else 1) if support else 0
        trust = x * direction * orientation
        features = np.column_stack([x, np.sign(x), trust, trust, trust])
        raw["strength"][stage] = 2 / (1 + np.exp(-features @ data["beta"])) - 1
    raw["lateDot"] = raw["strength"][..., None, None] * np.array([[0.02], [-0.02]])
    raw["lateDelta"] = abs(raw["lateDot"])
    raw["logits"][16] = [[0, 4], [2, 0]]
    raw["logits"][17] = [[0, 2], [0, 2]]
    return data, raw, old


class LearnedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.raw, cls.old = _fixture()

    def test_signals_votes_and_all_control_indices(self):
        clean, damaged, reads, writes, extra, restore, signal = audit(
            self.data, self.raw
        )
        self.assertEqual(clean.shape, (47, 128))
        self.assertEqual(signal.shape, (8, 128))
        for x in (clean, damaged, extra):
            self.assertEqual(x.dtype, np.int8)
        np.testing.assert_array_equal(clean[:20], self.old[0][:20])
        np.testing.assert_array_equal(clean[35:], self.old[0][20:])
        np.testing.assert_array_equal(clean[17], 1)
        np.testing.assert_array_equal(clean[32], -1)
        np.testing.assert_array_equal(clean[33], -1)
        np.testing.assert_array_equal(clean[34], 0)
        np.testing.assert_array_equal(damaged, self.old[1])
        np.testing.assert_array_equal(extra, self.old[4])
        np.testing.assert_allclose(reads, np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(writes, np.zeros(4), atol=1e-12)
        np.testing.assert_array_equal(restore, [0, 0])
        np.testing.assert_allclose(
            signal, self.raw["strength"][[5, 6, 7, 8, 9, 10, 13, 14]], atol=1e-12
        )
        for base, offset in enumerate((-0.5, -2, -8)):
            for j, factor in enumerate((1, 4, 16, 64)):
                expected = np.sign(offset + signal[0] * factor)
                np.testing.assert_array_equal(clean[20 + 4 * base + j], expected)

    def test_two_restorations_and_old_writes(self):
        raw = {key: x.copy() for key, x in self.raw.items()}
        raw["logits"][15, :2, 0, 0] -= 3
        raw["logits"][18, :3, 0, 0] -= 7
        raw["lateDot"][17, 2, 0, 0] += 1.3e-6
        raw["lateDelta"][16, 2, 0, 0] += 0.9e-6
        raw["read"][18, 1, 2] += 4e-9
        _, _, reads, writes, _, restore, _ = audit(self.data, raw)
        np.testing.assert_array_equal(restore, [7, 5])
        np.testing.assert_allclose(reads, [4e-9, 0, 0], atol=1e-12)
        np.testing.assert_allclose(writes, [0, 0, 0.9e-6, 1.3e-6], atol=1e-12)

    def test_random_kernels_against_frozen_torch_layer(self):
        import torch
        from rtm_repair_freshtrust_layer import LearnedMemory
        from rtm_repair_reliant_layer import KernelMemory

        rng = np.random.default_rng(713721)
        support = rng.normal(size=(16, 4, 4, 7))
        query = rng.normal(size=(128, 4, 7))
        route = self.data["index"][:, :2]
        slot = 2 * route[:, 0] + route[:, 1]
        gram = np.einsum("scid,scjd->scij", support, support)
        cross = np.einsum("tcd,tcid->tci", query, support[slot])
        data = dict(self.data, gram=gram, cross=cross, beta=rng.normal(size=20))
        raw = {key: x.copy() for key, x in self.raw.items()}
        layer = LearnedMemory(gram, torch.from_numpy(raw["axis"]), data["beta"])
        operands = torch.from_numpy(cross), torch.from_numpy(route)
        for stage in range(3, 19):
            signs = np.empty(64, dtype=int)
            signs[self.data["order"]] = raw["labels"][stage, :, 0]
            layer.replace(torch.from_numpy(signs))
            if stage in (16, 17):
                x, u = KernelMemory.read(layer, *operands)
            else:
                x, u = layer.read(*operands, unweighted=stage == 4)
            raw["read"][stage] = x.numpy()
            raw["strength"][stage] = u.numpy()
            raw["weight"][stage] = layer.weight.numpy()
        self.assertFalse(torch.allclose(layer.agreement, layer.margin))
        self.assertFalse(torch.allclose(layer.margin, layer.cosine))
        raw["lateDot"] = raw["strength"][..., None, None] * np.array([[0.02], [-0.02]])
        raw["lateDelta"] = abs(raw["lateDot"])
        _, _, reads, _, _, _, signal = audit(data, raw)
        np.testing.assert_allclose(reads, 0, atol=1e-12)
        np.testing.assert_allclose(
            signal, raw["strength"][[5, 6, 7, 8, 9, 10, 13, 14]], atol=1e-12
        )

    def test_reject_swapped_readout_even_if_physical_step_matches(self):
        for stage in (3, 4, 5, 7, 9, 11, 13, 14, 15, 16, 17, 18):
            raw = dict(self.raw)
            raw["strength"] = raw["strength"].copy()
            raw["strength"][stage] = raw["strength"][
                16 if stage < 16 or stage == 18 else 5
            ]
            raw["lateDot"] = raw["strength"][..., None, None] * np.array(
                [[0.02], [-0.02]]
            )
            raw["lateDelta"] = abs(raw["lateDot"])
            with (
                self.subTest(stage=stage),
                self.assertRaisesRegex(ValueError, "strength"),
            ):
                audit(self.data, raw)

    def test_invalid_geometry_and_traces(self):
        for stage, key in (
            (13, "labels"),
            (14, "weight"),
            (15, "read"),
            (16, "delta"),
            (16, "weight"),
            (17, "dot"),
            (17, "marker"),
            (17, "lateDelta"),
            (18, "labels"),
            (18, "lateDot"),
            (18, "logits"),
        ):
            value = self.raw[key].copy()
            value[stage].flat[0] += np.nan if key == "logits" else 1
            with self.subTest(stage=stage, key=key), self.assertRaises(ValueError):
                audit(self.data, {**self.raw, key: value})
        for bad in (np.zeros(19), np.zeros(20), np.full(20, np.nan)):
            with self.assertRaises(ValueError):
                audit(dict(self.data, beta=bad), self.raw)
        with self.assertRaises(ValueError):
            audit(self.data, dict(self.raw, lateDot=self.raw["lateDot"][:18]))
