"""Synthetic independent checks of conditional editing on two report streams."""

import unittest
from math import tanh
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayanchorread_policy as lock
from test_repair_memodaythin_policy import capture, fixture


def panel(obs, ep, width=8):
    rng = np.random.default_rng(105 + width)
    raw = capture(obs, ep, width)
    raw["timedP"][[0, 4]] = raw["timedP"][3]
    raw["midHidden"] = raw["trainHidden"][..., ::-1].copy()
    for name in ("mean", "scale", "coef"):
        raw["mid" + name.title()] = raw[name][:, ::-1].copy()
    for prefix, allowed in (("timed", (3, 6)), ("intervention", range(4))):
        prob = raw[prefix + "P"]
        a, b = rng.uniform(-2, 2, size=(2, *prob.shape))
        if prefix == "timed":
            a[:3] = b[:3] = 0
        gate = np.zeros(prob.shape, dtype=np.int64)
        for arm in allowed:
            for i, j in np.ndindex(64, 4):
                index = (arm, i, j)
                p = prob[index]
                s, t = (b[index], a[index]) if p > 0.5 else (a[index], b[index])
                w = max(p, 1 - p)
                if w > 0.50001 and (s > 0) != (t > 0):
                    gate[index] = int((1 - w) * abs(tanh(t)) > w * abs(tanh(s)))
        raw[prefix + "A"] = a
        raw[prefix + "B"] = b
        raw[prefix + "Gate"] = gate
    return raw


class AnchorReadTest(unittest.TestCase):
    def test_two_backbones_and_strict_signs_without_new_labels(self):
        obs, ep = fixture()
        records = {
            8927: obs,
            8928: ep,
            8929: panel(obs, ep, 7),
            8930: panel(obs, ep, 11),
        }
        pins = {n: str(n) for n in records}
        with (
            patch.object(lock.data, "PINS", pins),
            patch.object(lock.data, "read", side_effect=records.__getitem__),
            patch.object(
                lock.data, "labels", side_effect=AssertionError("Outcome leak")
            ),
        ):
            meta, out = lock.report()
        self.assertEqual(meta["run"], 8931)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(set(out), {"pred", "intervention"})
        for key, score, size in (
            ("pred", "timedScore", 7),
            ("intervention", "interventionScore", 4),
        ):
            self.assertEqual(out[key].shape, (2, size, 64, 4))
            self.assertEqual(out[key].dtype, np.int64)
            for model in range(2):
                np.testing.assert_array_equal(
                    out[key][model], records[8929 + model][score] > 0
                )

    def test_reader_binding_and_every_probability_arm(self):
        obs, ep = fixture()
        row = panel(obs, ep)
        for key in ("coef", "midCoef", "midMean", "midScale", "binding", "timedPred"):
            bad = row[key].copy()
            bad.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                lock.policy(obs, ep, row | {key: bad})
        for key in ("timedP", "interventionP"):
            for arm in range(len(row[key])):
                bad = row[key].copy()
                bad[arm, 33, 2] += 1e-4
                with self.subTest(key=key, arm=arm), self.assertRaises(ValueError):
                    lock.policy(obs, ep, row | {key: bad})

    def test_all_edit_and_no_edit_controls(self):
        obs, ep = fixture()
        row = panel(obs, ep)
        for key in ("timedGate", "interventionGate"):
            for arm in range(len(row[key])):
                bad = row[key].copy()
                bad[arm, 0, 0] ^= 1
                with self.subTest(key=key, arm=arm), self.assertRaises(ValueError):
                    lock.policy(obs, ep, row | {key: bad})
        row["timedA"][2, 0, 0] = 0.2
        with self.assertRaisesRegex(ValueError, "unprobed"):
            lock.policy(obs, ep, row)

    def test_neutral_weight_zero_score_and_opposite_directions(self):
        obs, ep = fixture()
        ep["weight"][:3] = [0.75, 0.75, 0.500004]
        ep["choice"][:3] = [0, 1, 1]
        row = panel(obs, ep)
        for i in range(3):
            selected, other = ("A", "B") if i == 0 else ("B", "A")
            row["timed" + selected][3, i] = [0, 0, 0.02, 0.02]
            row["timed" + other][3, i] = [1, -1, 1, -1]
            row["timedGate"][3, i] = [1, 0, 0, 1] if i != 2 else 0
        lock.policy(obs, ep, row)
        row["timedGate"][3, 2, 0] = 1
        with self.assertRaisesRegex(ValueError, "gate"):
            lock.policy(obs, ep, row)

    def test_only_float32_boundary_can_change_comparison(self):
        obs, ep = fixture()
        ep["weight"][0] = 0.75
        ep["choice"][0] = 0
        row = panel(obs, ep)
        idx = (3, 0, 0)
        row["timedA"][idx] = np.arctanh(0.2)
        row["timedB"][idx] = np.arctanh(-0.60000001)
        row["timedGate"][idx] = 0
        lock.policy(obs, ep, row)
        row["timedB"][idx] = np.arctanh(-0.6001)
        with self.assertRaisesRegex(ValueError, "gate"):
            lock.policy(obs, ep, row)
