"""Independently exercise the single-view prediction, edit and repair checks."""

import unittest

import numpy as np
from rtm_repair_memodayteach_policy import decisions, parity
from rtm_repair_memodayteach_recount import check
from rtm_repair_memodayteach_score import effects
from rtm_repair_memodayteach_verify import mechanism


class SingleView(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(862701)

        def rand(*shape):
            return rng.normal(size=shape).astype(np.float32)

        days = np.arange(32) % 8
        test = np.stack((days, (days + 1) % 8), axis=1)
        wrong = np.stack((days, (days + 3) % 8), axis=1)
        self.ep = {
            "test": test,
            "wrong": wrong,
            "restored": test,
            "m_center": np.zeros((2, 5)),
            "m_learned": np.zeros((3, 2, 2, 5)),
            "m_orientation": np.ones(3),
            "m_single": np.zeros((3, 2, 5)),
            "m_single_mean_h": np.zeros(5),
            "m_finalMean": np.zeros(5),
            "m_linearF_v": np.zeros((3, 5)),
            "m_internal_v": np.zeros((3, 8, 5)),
        }
        self.ep["m_learned"][:, 0, 1] = 1
        raw = {k: rand(256, 5) for k in ("h", "final", "other_h", "other_final")}
        raw["h"].fill(1)
        raw["off"] = rand(256, 8)
        raw["values"] = rand(3, 256, 8, 8)
        raw["linear"] = np.zeros((3, 256), dtype=np.float32)
        raw["oldGate"] = raw["pairedGate"] = np.zeros((3, 256))
        raw["student"] = rng.normal(size=(3, 256))
        pos = np.repeat(np.tanh(raw["student"])[..., None], 5, axis=-1)
        raw["delta"] = np.stack((pos, -pos), axis=1)
        raw["dayDelta"] = np.zeros((3, 120, 5))
        raw["oldLogits"] = rand(3, 256, 8)
        raw["oldMargin"] = raw["oldLogits"][:, :, 0] - raw["oldLogits"][:, :, 1]
        for k, m in (
            ("logits", "margin"),
            ("hardLogits", "hardMargin"),
            ("pairedLogits", "pairedMargin"),
        ):
            x = rand(3, 2, 256, 8)
            x[:, :, 0] = 0
            raw[k] = x
            v = x[..., 0] - x[..., 1]
            raw[m] = v[:, 0] - v[:, 1]
        raw["timedOrder"] = (
            np.random.default_rng(858404)
            .permutation(np.arange(256) % 32)
            .reshape(32, 8)
        )
        self.z = rng.normal(size=(3, 3, 256, 7))
        y = decisions(raw, test, self.z)
        idx = raw["timedOrder"].ravel()
        raw["timedPred"] = np.stack(
            [y[0, k, np.arange(256), idx].reshape(32, 8) for k in (0, 3, 4, 16)], axis=1
        )
        raw["timedMask"] = np.broadcast_to(
            np.array([0, 0, 0, 1], bool)[None, :, None], (32, 4, 8)
        ).copy()
        i = np.arange(120)
        p, o = i * 256 // 120, i % 32
        raw["sample"] = 32 * p + o
        selected = (raw["margin"] < 0).astype(int)
        receipt = np.stack(
            [
                raw["values"][
                    np.arange(3)[:, None, None], np.arange(256)[:, None], x.T[selected]
                ]
                for x in (wrong, test)
            ],
            axis=1,
        )
        raw["receipt"] = receipt
        raw["live"] = np.concatenate(
            [raw["logits"][:, :, p], receipt[:, 1, p, o][:, None]], axis=1
        )
        self.raw = raw
        self.y = y

    def test_opposed_writes_and_recovery(self):
        self.assertTrue(mechanism(self.raw, self.ep, "m")["validMechanism"])
        self.raw["live"][0, 1, 2, 1] += 10
        self.assertFalse(mechanism(self.raw, self.ep, "m")["validMechanism"])
        self.raw["delta"][0, 1, 1, 0] += 1
        with self.assertRaises(AssertionError):
            mechanism(self.raw, self.ep, "m")

    def test_full_recount_and_timing(self):
        rec = check(self.raw, self.ep["test"], self.z)
        np.testing.assert_array_equal(rec["prediction"], self.y)
        self.assertFalse(rec["mismatch"].any())
        self.raw["timedMask"][1, 0, 0] = True
        self.assertEqual(parity(self.raw, self.y)[1, 0], 1)
        self.raw["timedPred"][3, 1, 3] ^= 1
        np.testing.assert_array_equal(
            parity(self.raw, self.y),
            check(self.raw, self.ep["test"], self.z)["mismatch"],
        )

    def test_gain_and_damaged_answers(self):
        x = np.stack([self.y, self.y])
        y = self.y[0, 3]
        changes = effects(x, y)
        self.assertEqual(changes["fixed"][0, 0, 2], 0)
        self.assertEqual(changes["changedVs"][0, 0, 2], changes["broken"][0, 0, 2])
