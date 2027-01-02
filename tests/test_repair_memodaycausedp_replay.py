"""Independent replay checks with synthetic fresh-only and paired policies."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycausedp_replay as verify
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwincache_measure import probe


def fixture():
    rows = []
    for state in product(range(9), range(9), range(5), range(5), range(5)):
        spent = sum(state) + sum(state[2:])
        if spent <= 8:
            paired = 1 if state[0] else 2 if state[1] else 0
            actions = (-1, -1) if spent == 8 else (0, 0 if spent < 4 else paired)
            rows.append((*state, *actions))
    values = np.array(rows, np.int8)
    plan = {"states": values[:, :5], "standard": values[:, 5], "actions": values[:, 6]}
    route = np.arange(64, dtype=np.int32).reshape(32, 2)
    bank = generate(route, 964001, count=3)
    prefix = (3, 2, 2, 4, 2)
    rng = np.random.default_rng(964002)
    bank.update(
        schedule=np.stack([rng.permutation(2) for _ in range(48)])
        .reshape(prefix)
        .astype(np.int8),
        build=np.asarray(10),
        pages=np.array([2, 4096]),
        ns=np.ones((*prefix, 2), np.int64),
        prob=np.empty((*prefix, 32)),
    )
    for k in ("site", "copy", "reply"):
        bank[k] = np.empty((*prefix, 8), np.int8)
    for idx in np.ndindex(prefix):
        h, r, t, phase, policy = idx
        source = (
            bank["cache"][h, r, t]
            if phase % 2
            else np.tile(bank["truth"][h, t], (2, 1))
        )
        log, p = probe(
            lambda a, b, db=source: db[a, b],
            bank["old"][h],
            bank["order"][h],
            ("fresh", "pairs")[policy],
        )
        bank["site"][idx], bank["copy"][idx], bank["reply"][idx] = zip(
            *log, strict=True
        )
        bank["prob"][idx] = p
    return bank, plan


class EvidenceReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.plan = fixture()

    def test_order_and_posterior(self):
        bank = self.bank
        ticks, cause, prior = verify._replay(bank, self.plan)
        for a in (ticks, cause, prior):
            self.assertEqual(a.shape, (2, 3, 2, 2, 4, 32))
            self.assertEqual(a.dtype, np.uint8)
            np.testing.assert_array_equal(a[..., :2, :], a[..., 2:, :])
        old = bank["old"][None, :, None, None, None, :]
        p = np.moveaxis(bank["prob"], -2, 0)
        np.testing.assert_array_equal(ticks, 1 + old * np.sign(0.5 - p))
        np.testing.assert_array_equal(prior, np.broadcast_to(1 + old, ticks.shape))
        # Distinct singleton sites do not distinguish the two worlds.
        np.testing.assert_array_equal(cause[0], 2)
        self.assertTrue((cause[1] != 2).any())

    def test_invalid_plan_and_actions(self):
        plan = self.plan
        flipped = plan | {"actions": plan["standard"]}
        with self.assertRaises(AssertionError):
            verify._replay(self.bank, flipped)
        bad = plan["standard"].copy()
        bad[0] = 2
        with self.assertRaises(ValueError):
            verify._replay(self.bank, plan | {"standard": bad})
        rows = plan["states"].copy()
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            verify._replay(self.bank, plan | {"states": rows})

    def test_corruption(self):
        for key in (
            "build",
            "pages",
            "ns",
            "schedule",
            "site",
            "copy",
            "reply",
            "prob",
            "cache",
        ):
            arr = self.bank[key].copy()
            if key in ("site", "copy", "reply", "prob"):
                arr[0, 0, 0, ::2, 1, 0] += 1
            elif key == "cache":
                arr[0, 1, 0, 1, 0] *= -1
            elif key == "schedule":
                arr.flat[0] = 3
            else:
                arr.flat[0] = 0
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                verify._replay(self.bank | {key: arr}, self.plan)
        restored = self.bank["reply"].copy()
        restored[0, 0, 0, 3, 0, 0] *= -1
        with self.assertRaises(AssertionError):
            verify._replay(self.bank | {"reply": restored}, self.plan)

    def test_regeneration_rejects_wrong_route(self):
        route = self.bank["route"]
        with (
            patch.object(verify.history, "read", return_value={"route": route}),
            self.assertRaises(AssertionError),
        ):
            verify.replay(self.bank | {"route": route + 1}, self.plan)
